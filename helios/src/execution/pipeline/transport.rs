/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! High-throughput multi-rail TCP striping, socket tuning, and negotiated stage data planes.

use std::net::{SocketAddr, TcpListener, TcpStream};
use std::ops::Range;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc;
#[cfg(test)]
use std::sync::Mutex;
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use crate::{Error, Result};

use super::numa::{detect_ip_numa_node, pin_current_thread_to_numa_with_allowed};
use super::protocol::{
    ACCEPT_POLL_INTERVAL_PROTOCOL, HANDSHAKE_TIMEOUT, MAX_STAGE_RAILS, STEP_TIMEOUT, SliceReader,
    constant_time_eq, generate_nonce, hmac_blake2b_256_bytes, io_err, is_allowed_stage_ip,
    read_exact_retry, stage_err, write_all_slices, write_u32,
};

pub(super) const STRIPE_THRESHOLD_BYTES: usize = 256 * 1024;
const SOCKET_BUF_BYTES: i32 = 8 * 1024 * 1024;
const RAIL_CONNECT_MAGIC: [u8; 8] = *b"FLRRAIL1";
const RAIL_CHUNK_MAGIC: u32 = 0x524c_5f31;
const RAIL_CHUNK_HDR_BYTES: usize = 24;

/// Split `total` bytes into `rails` contiguous ranges (`4096`-byte aligned boundaries when large).
pub(crate) fn split_stripe_ranges(total: usize, rails: usize) -> Vec<Range<usize>> {
    if rails <= 1 || total == 0 {
        return vec![0..total];
    }
    let align = if total >= rails * 4096 { 4096 } else { 1 };
    let mut ranges = Vec::with_capacity(rails);
    let mut start = 0usize;
    for r in 0..rails {
        let remaining_rails = rails - r;
        let end = if remaining_rails == 1 {
            total
        } else {
            let remaining = total.saturating_sub(start);
            let target = remaining / remaining_rails;
            let aligned = if align > 1 {
                ((target + align - 1) / align) * align
            } else {
                target
            };
            start.saturating_add(aligned).min(total)
        };
        ranges.push(start..end);
        start = end;
    }
    ranges
}

/// Apply low-latency TCP_NODELAY and 8 MiB kernel socket buffers (best-effort on OS clamps).
pub(super) fn configure_data_socket(stream: &TcpStream) -> Result<()> {
    stream.set_nodelay(true).map_err(io_err)?;
    stream.set_nonblocking(false).map_err(io_err)?;
    #[cfg(unix)]
    {
        use std::os::unix::io::AsRawFd;
        let fd = stream.as_raw_fd();
        let size = SOCKET_BUF_BYTES as libc::c_int;
        let len = std::mem::size_of::<libc::c_int>() as libc::socklen_t;
        unsafe {
            let _ = libc::setsockopt(
                fd,
                libc::SOL_SOCKET,
                libc::SO_SNDBUF,
                &size as *const libc::c_int as *const libc::c_void,
                len,
            );
            let _ = libc::setsockopt(
                fd,
                libc::SOL_SOCKET,
                libc::SO_RCVBUF,
                &size as *const libc::c_int as *const libc::c_void,
                len,
            );
        }
    }
    Ok(())
}

/// Connect to `addr` before `timeout` expires, retrying transient connection refusals.
pub(super) fn connect_tcp_before_deadline(addr: SocketAddr, timeout: Duration) -> Result<TcpStream> {
    let deadline = Instant::now() + timeout;
    loop {
        let now = Instant::now();
        if now >= deadline {
            return Err(io_err(std::io::Error::new(
                std::io::ErrorKind::TimedOut,
                format!("timed out connecting stage TCP rail to {addr}"),
            )));
        }
        let remaining = deadline.saturating_duration_since(now);
        match TcpStream::connect_timeout(&addr, remaining) {
            Ok(stream) => return Ok(stream),
            Err(error)
                if matches!(
                    error.kind(),
                    std::io::ErrorKind::ConnectionRefused
                        | std::io::ErrorKind::Interrupted
                        | std::io::ErrorKind::TimedOut
                ) && Instant::now() < deadline =>
            {
                thread::sleep(Duration::from_millis(10));
            }
            Err(error) => return Err(io_err(error)),
        }
    }
}

fn accept_tcp_before_deadline(
    listener: &TcpListener,
    timeout: Duration,
    stop: &AtomicBool,
) -> Result<TcpStream> {
    listener.set_nonblocking(true).map_err(io_err)?;
    let deadline = Instant::now() + timeout;
    loop {
        if stop.load(Ordering::Relaxed) {
            return Err(stage_err("upstream stage stopped while accepting TCP rail"));
        }
        match listener.accept() {
            Ok((stream, peer_addr)) => {
                if !is_allowed_stage_ip(peer_addr.ip()) {
                    drop(stream);
                    return Err(stage_err(format!(
                        "rejected stage TCP rail connection from disallowed address {}",
                        peer_addr.ip()
                    )));
                }
                return Ok(stream);
            }
            Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {
                if Instant::now() >= deadline {
                    return Err(io_err(std::io::Error::new(
                        std::io::ErrorKind::TimedOut,
                        "timed out waiting for stage TCP rail connection",
                    )));
                }
                thread::sleep(ACCEPT_POLL_INTERVAL_PROTOCOL);
            }
            Err(error) if error.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(error) => return Err(io_err(error)),
        }
    }
}

fn rail_client_mac(
    session_key: &[u8; 32],
    rail_index: u32,
    challenge: &[u8; 32],
) -> [u8; 32] {
    let idx = rail_index.to_le_bytes();
    hmac_blake2b_256_bytes(session_key, b"flare-stage-tcp-rail-req-v1", &[&idx, challenge])
}

fn rail_server_mac(
    session_key: &[u8; 32],
    rail_index: u32,
    challenge: &[u8; 32],
) -> [u8; 32] {
    let idx = rail_index.to_le_bytes();
    hmac_blake2b_256_bytes(session_key, b"flare-stage-tcp-rail-ack-v1", &[&idx, challenge])
}

fn send_rail_chunk(
    stream: &mut TcpStream,
    seq: u64,
    rail_index: u32,
    payload: &[u8],
) -> Result<()> {
    let mut hdr = [0u8; RAIL_CHUNK_HDR_BYTES];
    hdr[0..4].copy_from_slice(&RAIL_CHUNK_MAGIC.to_le_bytes());
    hdr[4..12].copy_from_slice(&seq.to_le_bytes());
    hdr[12..16].copy_from_slice(&rail_index.to_le_bytes());
    hdr[16..24].copy_from_slice(&(payload.len() as u64).to_le_bytes());
    if payload.is_empty() {
        write_all_slices(stream, &[&hdr]).map_err(io_err)
    } else {
        write_all_slices(stream, &[&hdr, payload]).map_err(io_err)
    }
}

fn recv_rail_chunk(
    stream: &mut TcpStream,
    expected_seq: u64,
    expected_rail: u32,
    dst: &mut [u8],
) -> Result<()> {
    let mut hdr = [0u8; RAIL_CHUNK_HDR_BYTES];
    read_exact_retry(stream, &mut hdr).map_err(io_err)?;
    let magic = u32::from_le_bytes(hdr[0..4].try_into().unwrap());
    let seq = u64::from_le_bytes(hdr[4..12].try_into().unwrap());
    let rail = u32::from_le_bytes(hdr[12..16].try_into().unwrap());
    let len = u64::from_le_bytes(hdr[16..24].try_into().unwrap());
    if magic != RAIL_CHUNK_MAGIC {
        return Err(stage_err(format!(
            "invalid stage TCP rail chunk magic {magic:#x} on rail {expected_rail}"
        )));
    }
    if seq != expected_seq {
        return Err(stage_err(format!(
            "stage TCP rail {expected_rail} sequence mismatch: expected {expected_seq}, got {seq}"
        )));
    }
    if rail != expected_rail {
        return Err(stage_err(format!(
            "stage TCP rail index mismatch: expected {expected_rail}, got {rail}"
        )));
    }
    if len != dst.len() as u64 {
        return Err(stage_err(format!(
            "stage TCP rail {expected_rail} chunk length mismatch: expected {}, got {len}",
            dst.len()
        )));
    }
    if !dst.is_empty() {
        read_exact_retry(stream, dst).map_err(io_err)?;
    }
    Ok(())
}

enum RailWork {
    Send {
        seq: u64,
        rail_index: u32,
        ptr: usize,
        len: usize,
        reply: mpsc::SyncSender<Result<()>>,
    },
    Recv {
        seq: u64,
        rail_index: u32,
        ptr: usize,
        len: usize,
        reply: mpsc::SyncSender<Result<()>>,
    },
    Shutdown,
}

struct TcpRailWorker {
    tx: mpsc::SyncSender<RailWork>,
    join: Option<JoinHandle<()>>,
}

#[cfg(test)]
type RailTestHook = Arc<Mutex<Option<Arc<dyn Fn(u32) + Send + Sync>>>>;

impl TcpRailWorker {
    fn spawn(
        rail_index: u32,
        mut stream: TcpStream,
        numa_node: Option<usize>,
        base_allowed_cpus: Option<Vec<usize>>,
        #[cfg(test)] test_hook: RailTestHook,
    ) -> Result<Self> {
        configure_data_socket(&stream)?;
        stream.set_read_timeout(Some(STEP_TIMEOUT)).map_err(io_err)?;
        stream.set_write_timeout(Some(STEP_TIMEOUT)).map_err(io_err)?;
        let (tx, rx) = mpsc::sync_channel::<RailWork>(1);
        let join = thread::Builder::new()
            .name(format!("stage-tcp-rail-{rail_index}"))
            .spawn(move || {
                if let Some(node) = numa_node {
                    let _ = pin_current_thread_to_numa_with_allowed(
                        node,
                        base_allowed_cpus.as_deref(),
                    );
                }
                while let Ok(task) = rx.recv() {
                    match task {
                        RailWork::Send {
                            seq,
                            rail_index,
                            ptr,
                            len,
                            reply,
                        } => {
                            let slice = if len == 0 {
                                &[]
                            } else {
                                // SAFETY: Parent synchronously waits on `reply` while immutable slice lives.
                                unsafe { std::slice::from_raw_parts(ptr as *const u8, len) }
                            };
                            #[cfg(test)]
                            if let Some(hook) = test_hook.lock().unwrap().clone() {
                                hook(rail_index);
                            }
                            let res = send_rail_chunk(&mut stream, seq, rail_index, slice);
                            let _ = reply.send(res);
                        }
                        RailWork::Recv {
                            seq,
                            rail_index,
                            ptr,
                            len,
                            reply,
                        } => {
                            let slice = if len == 0 {
                                &mut []
                            } else {
                                // SAFETY: Parent splits disjoint mutable slices and waits on `reply`.
                                unsafe { std::slice::from_raw_parts_mut(ptr as *mut u8, len) }
                            };
                            #[cfg(test)]
                            if let Some(hook) = test_hook.lock().unwrap().clone() {
                                hook(rail_index);
                            }
                            let res = recv_rail_chunk(&mut stream, seq, rail_index, slice);
                            let _ = reply.send(res);
                        }
                        RailWork::Shutdown => break,
                    }
                }
            })
            .map_err(io_err)?;
        Ok(Self {
            tx,
            join: Some(join),
        })
    }

    fn shutdown(&mut self) {
        let _ = self.tx.send(RailWork::Shutdown);
        if let Some(join) = self.join.take() {
            let _ = join.join();
        }
    }
}

impl Drop for TcpRailWorker {
    fn drop(&mut self) {
        self.shutdown();
    }
}

/// RAII collector that ALWAYS waits for every dispatched worker's `reply_rx` before returning
/// or unwinding so no worker can keep dereferencing caller slice pointers on partial failure (HFI-03).
struct PendingRailReplies(Vec<mpsc::Receiver<Result<()>>>);

impl PendingRailReplies {
    fn with_capacity(cap: usize) -> Self {
        Self(Vec::with_capacity(cap))
    }

    fn push(&mut self, rx: mpsc::Receiver<Result<()>>) {
        self.0.push(rx);
    }

    fn finish(mut self, first_err: Option<Error>) -> Result<()> {
        let mut outcome = match first_err {
            Some(err) => Err(err),
            None => Ok(()),
        };
        for rx in self.0.drain(..) {
            let worker_res = rx
                .recv()
                .map_err(|_| stage_err("stage TCP rail worker disconnected"))
                .and_then(|r| r);
            if outcome.is_ok() {
                outcome = worker_res;
            }
        }
        outcome
    }
}

impl Drop for PendingRailReplies {
    fn drop(&mut self) {
        for rx in self.0.drain(..) {
            let _ = rx.recv();
        }
    }
}

/// Resolve the NIC NUMA node bound to this specific TCP socket's interface (HFI-18).
fn rail_socket_numa_node(stream: &TcpStream, fallback_numa: Option<usize>) -> Option<usize> {
    stream
        .local_addr()
        .ok()
        .and_then(|addr| detect_ip_numa_node(addr.ip()))
        .or_else(|| {
            stream
                .peer_addr()
                .ok()
                .and_then(|addr| detect_ip_numa_node(addr.ip()))
        })
        .or(fallback_numa)
}

/// Persistent worker pool owning extra authenticated TCP rails (`1..R`) alongside primary `stream_0`.
pub(super) struct StripedTcpTransport {
    workers: Vec<TcpRailWorker>,
    rail_numa_nodes: Vec<Option<usize>>,
    rail_tx_bytes: Vec<Arc<AtomicU64>>,
    rail_rx_bytes: Vec<Arc<AtomicU64>>,
    #[cfg(test)]
    test_hook: RailTestHook,
}

impl StripedTcpTransport {
    #[allow(dead_code)]
    pub(super) fn from_extra_streams(
        streams: Vec<TcpStream>,
        fallback_numa: Option<usize>,
    ) -> Result<Self> {
        Self::from_extra_streams_with_cpus(streams, fallback_numa, None)
    }

    pub(super) fn from_extra_streams_with_cpus(
        streams: Vec<TcpStream>,
        fallback_numa: Option<usize>,
        base_allowed_cpus: Option<&[usize]>,
    ) -> Result<Self> {
        let total = 1 + streams.len();
        let mut workers = Vec::with_capacity(streams.len());
        let mut rail_numa_nodes = Vec::with_capacity(streams.len());
        #[cfg(test)]
        let test_hook: RailTestHook = Arc::new(Mutex::new(None));
        for (i, stream) in streams.into_iter().enumerate() {
            let rail_numa = rail_socket_numa_node(&stream, fallback_numa);
            rail_numa_nodes.push(rail_numa);
            workers.push(TcpRailWorker::spawn(
                (i + 1) as u32,
                stream,
                rail_numa,
                base_allowed_cpus.map(ToOwned::to_owned),
                #[cfg(test)]
                Arc::clone(&test_hook),
            )?);
        }
        let rail_tx_bytes = (0..total).map(|_| Arc::new(AtomicU64::new(0))).collect();
        let rail_rx_bytes = (0..total).map(|_| Arc::new(AtomicU64::new(0))).collect();
        Ok(Self {
            workers,
            rail_numa_nodes,
            rail_tx_bytes,
            rail_rx_bytes,
            #[cfg(test)]
            test_hook,
        })
    }

    pub(super) fn total_rails(&self) -> usize {
        1 + self.workers.len()
    }

    #[allow(dead_code)]
    pub(super) fn worker_numa_nodes(&self) -> &[Option<usize>] {
        &self.rail_numa_nodes
    }

    pub(super) fn record_primary_tx(&self, bytes: usize) {
        self.rail_tx_bytes[0].fetch_add(bytes as u64, Ordering::Relaxed);
    }

    pub(super) fn record_primary_rx(&self, bytes: usize) {
        self.rail_rx_bytes[0].fetch_add(bytes as u64, Ordering::Relaxed);
    }

    #[cfg(test)]
    pub(super) fn transfer_byte_counts(&self) -> (Vec<u64>, Vec<u64>) {
        let tx = self
            .rail_tx_bytes
            .iter()
            .map(|c| c.load(Ordering::Relaxed))
            .collect();
        let rx = self
            .rail_rx_bytes
            .iter()
            .map(|c| c.load(Ordering::Relaxed))
            .collect();
        (tx, rx)
    }

    #[cfg(test)]
    fn set_test_hook(&self, hook: Arc<dyn Fn(u32) + Send + Sync>) {
        *self.test_hook.lock().unwrap() = Some(hook);
    }

    #[cfg(test)]
    fn simulate_worker_exit(&mut self, worker_idx: usize) {
        self.workers[worker_idx].shutdown();
    }

    pub(super) fn send_striped(
        &self,
        primary: &mut TcpStream,
        seq: u64,
        payload: &[u8],
    ) -> Result<()> {
        let total = self.total_rails();
        let ranges = split_stripe_ranges(payload.len(), total);
        let mut replies = PendingRailReplies::with_capacity(self.workers.len());
        let mut dispatch_err = None;
        for (idx, worker) in self.workers.iter().enumerate() {
            let r = idx + 1;
            let slice = &payload[ranges[r].clone()];
            let (reply_tx, reply_rx) = mpsc::sync_channel(1);
            if worker
                .tx
                .send(RailWork::Send {
                    seq,
                    rail_index: r as u32,
                    ptr: if slice.is_empty() {
                        std::ptr::NonNull::<u8>::dangling().as_ptr() as usize
                    } else {
                        slice.as_ptr() as usize
                    },
                    len: slice.len(),
                    reply: reply_tx,
                })
                .is_err()
            {
                dispatch_err = Some(stage_err("stage TCP rail worker exited unexpectedly"));
                break;
            }
            replies.push(reply_rx);
        }
        let primary_err = if dispatch_err.is_none() {
            send_rail_chunk(primary, seq, 0, &payload[ranges[0].clone()]).err()
        } else {
            None
        };
        let outcome = replies.finish(dispatch_err.or(primary_err));
        if outcome.is_ok() {
            for (r, range) in ranges.iter().enumerate() {
                self.rail_tx_bytes[r].fetch_add(range.len() as u64, Ordering::Relaxed);
            }
        }
        outcome
    }

    pub(super) fn recv_striped(
        &self,
        primary: &mut TcpStream,
        seq: u64,
        dst: &mut [u8],
    ) -> Result<()> {
        let total = self.total_rails();
        let ranges = split_stripe_ranges(dst.len(), total);
        let (first_slice, mut rest) = dst.split_at_mut(ranges[0].end);
        let mut base = ranges[0].end;
        let mut replies = PendingRailReplies::with_capacity(self.workers.len());
        let mut dispatch_err = None;
        for (idx, worker) in self.workers.iter().enumerate() {
            let r = idx + 1;
            let range = &ranges[r];
            let chunk_len = range.end - base;
            let (chunk, next_rest) = rest.split_at_mut(chunk_len);
            rest = next_rest;
            base = range.end;
            let (reply_tx, reply_rx) = mpsc::sync_channel(1);
            if worker
                .tx
                .send(RailWork::Recv {
                    seq,
                    rail_index: r as u32,
                    ptr: if chunk.is_empty() {
                        std::ptr::NonNull::<u8>::dangling().as_ptr() as usize
                    } else {
                        chunk.as_mut_ptr() as usize
                    },
                    len: chunk.len(),
                    reply: reply_tx,
                })
                .is_err()
            {
                dispatch_err = Some(stage_err("stage TCP rail worker exited unexpectedly"));
                break;
            }
            replies.push(reply_rx);
        }
        let primary_err = if dispatch_err.is_none() {
            recv_rail_chunk(primary, seq, 0, first_slice).err()
        } else {
            None
        };
        let outcome = replies.finish(dispatch_err.or(primary_err));
        if outcome.is_ok() {
            for (r, range) in ranges.iter().enumerate() {
                self.rail_rx_bytes[r].fetch_add(range.len() as u64, Ordering::Relaxed);
            }
        }
        outcome
    }
}

/// Authenticate and connect all extra TCP rails on downstream (`extra_connect_addrs`).
pub(super) fn connect_extra_tcp_rails(
    addrs: &[SocketAddr],
    session_key: &[u8; 32],
    challenge: &[u8; 32],
    timeout: Duration,
) -> Result<Vec<TcpStream>> {
    if addrs.len() >= MAX_STAGE_RAILS {
        return Err(stage_err("extra TCP rails exceed MAX_STAGE_RAILS"));
    }
    let mut streams = Vec::with_capacity(addrs.len());
    for (idx, &addr) in addrs.iter().enumerate() {
        let rail_idx = (idx + 1) as u32;
        let mut stream = connect_tcp_before_deadline(addr, timeout)?;
        configure_data_socket(&stream)?;
        stream
            .set_read_timeout(Some(HANDSHAKE_TIMEOUT))
            .map_err(io_err)?;
        stream
            .set_write_timeout(Some(HANDSHAKE_TIMEOUT))
            .map_err(io_err)?;
        let mac = rail_client_mac(session_key, rail_idx, challenge);
        let mut hello = [0u8; 8 + 4 + 32];
        hello[0..8].copy_from_slice(&RAIL_CONNECT_MAGIC);
        hello[8..12].copy_from_slice(&rail_idx.to_le_bytes());
        hello[12..44].copy_from_slice(&mac);
        write_all_slices(&mut stream, &[&hello]).map_err(io_err)?;

        let mut ack = [0u8; 32];
        read_exact_retry(&mut stream, &mut ack).map_err(io_err)?;
        let expected_ack = rail_server_mac(session_key, rail_idx, challenge);
        if !constant_time_eq(&ack, &expected_ack) {
            return Err(stage_err(format!(
                "upstream TCP rail {rail_idx} failed session authentication"
            )));
        }
        stream.set_read_timeout(Some(STEP_TIMEOUT)).map_err(io_err)?;
        stream.set_write_timeout(Some(STEP_TIMEOUT)).map_err(io_err)?;
        streams.push(stream);
    }
    Ok(streams)
}

/// Accept and authenticate extra TCP rails on upstream listeners (`extra_listeners`).
pub(super) fn accept_extra_tcp_rails(
    listeners: &[TcpListener],
    session_key: &[u8; 32],
    challenge: &[u8; 32],
    timeout: Duration,
    stop: &AtomicBool,
) -> Result<Vec<TcpStream>> {
    let mut streams = Vec::with_capacity(listeners.len());
    for (idx, listener) in listeners.iter().enumerate() {
        let expected_rail = (idx + 1) as u32;
        let mut stream = accept_tcp_before_deadline(listener, timeout, stop)?;
        configure_data_socket(&stream)?;
        stream
            .set_read_timeout(Some(HANDSHAKE_TIMEOUT))
            .map_err(io_err)?;
        stream
            .set_write_timeout(Some(HANDSHAKE_TIMEOUT))
            .map_err(io_err)?;
        let mut hello = [0u8; 8 + 4 + 32];
        read_exact_retry(&mut stream, &mut hello).map_err(io_err)?;
        if hello[0..8] != RAIL_CONNECT_MAGIC {
            return Err(stage_err("invalid stage TCP rail magic"));
        }
        let rx_idx = u32::from_le_bytes(hello[8..12].try_into().unwrap());
        if rx_idx != expected_rail {
            return Err(stage_err(format!(
                "stage TCP rail index mismatch: expected {expected_rail}, got {rx_idx}"
            )));
        }
        let expected_mac = rail_client_mac(session_key, expected_rail, challenge);
        let rx_mac: [u8; 32] = hello[12..44].try_into().unwrap();
        if !constant_time_eq(&rx_mac, &expected_mac) {
            return Err(stage_err(format!(
                "downstream TCP rail {expected_rail} authentication failed"
            )));
        }
        let ack = rail_server_mac(session_key, expected_rail, challenge);
        write_all_slices(&mut stream, &[&ack]).map_err(io_err)?;
        stream.set_read_timeout(Some(STEP_TIMEOUT)).map_err(io_err)?;
        stream.set_write_timeout(Some(STEP_TIMEOUT)).map_err(io_err)?;
        streams.push(stream);
    }
    Ok(streams)
}

pub(super) fn encode_data_setup_req_tcp(
    session_key: &[u8; 32],
    client_challenge: &[u8; 32],
    extra_tcp_rails: usize,
    rdma_payload: &[u8],
) -> Vec<u8> {
    let mut out = Vec::with_capacity(32 + 1 + 4 + rdma_payload.len() + 32);
    out.extend_from_slice(client_challenge);
    out.push(extra_tcp_rails as u8);
    write_u32(&mut out, rdma_payload.len() as u32);
    out.extend_from_slice(rdma_payload);
    let mac = hmac_blake2b_256_bytes(session_key, b"flare-stage-data-setup-req-v1", &[&out]);
    out.extend_from_slice(&mac);
    out
}

pub(super) fn decode_data_setup_req<'a>(
    session_key: &[u8; 32],
    body: &'a [u8],
) -> Result<([u8; 32], usize, &'a [u8])> {
    if body.len() < 32 {
        return Err(stage_err("truncated stage DATA_SETUP_REQ"));
    }
    let (payload, rx_mac) = body.split_at(body.len() - 32);
    let rx_arr: &[u8; 32] = rx_mac
        .try_into()
        .map_err(|_| stage_err("invalid stage DATA_SETUP_REQ MAC length"))?;
    let expected_mac =
        hmac_blake2b_256_bytes(session_key, b"flare-stage-data-setup-req-v1", &[payload]);
    if !constant_time_eq(rx_arr, &expected_mac) {
        return Err(stage_err("stage DATA_SETUP_REQ authentication failed"));
    }
    let mut reader = SliceReader::new(payload);
    let client_challenge = reader.read_array_32()?;
    let extra_tcp_rails = reader.read_u8()? as usize;
    if extra_tcp_rails >= MAX_STAGE_RAILS {
        return Err(stage_err("requested TCP rails exceed limit"));
    }
    let rdma_len = reader.read_u32()? as usize;
    let rdma_bytes = reader.read_bytes(rdma_len)?;
    reader.finish()?;
    Ok((client_challenge, extra_tcp_rails, rdma_bytes))
}

pub(super) fn encode_data_setup_ok(
    session_key: &[u8; 32],
    client_challenge: &[u8; 32],
    agreed_extra_tcp: usize,
    server_challenge: &[u8; 32],
    rdma_payload: &[u8],
) -> Vec<u8> {
    let mut out = Vec::with_capacity(1 + 32 + 4 + rdma_payload.len() + 32);
    out.push(agreed_extra_tcp as u8);
    out.extend_from_slice(server_challenge);
    write_u32(&mut out, rdma_payload.len() as u32);
    out.extend_from_slice(rdma_payload);
    let mac = hmac_blake2b_256_bytes(
        session_key,
        b"flare-stage-data-setup-ok-v1",
        &[client_challenge, &out],
    );
    out.extend_from_slice(&mac);
    out
}

pub(super) fn decode_data_setup_ok<'a>(
    session_key: &[u8; 32],
    client_challenge: &[u8; 32],
    body: &'a [u8],
) -> Result<(usize, [u8; 32], &'a [u8])> {
    if body.len() < 32 {
        return Err(stage_err("truncated stage DATA_SETUP_OK"));
    }
    let (payload, rx_mac) = body.split_at(body.len() - 32);
    let rx_arr: &[u8; 32] = rx_mac
        .try_into()
        .map_err(|_| stage_err("invalid stage DATA_SETUP_OK MAC length"))?;
    let expected_mac = hmac_blake2b_256_bytes(
        session_key,
        b"flare-stage-data-setup-ok-v1",
        &[client_challenge, payload],
    );
    if !constant_time_eq(rx_arr, &expected_mac) {
        return Err(stage_err("stage DATA_SETUP_OK authentication failed"));
    }
    let mut reader = SliceReader::new(payload);
    let agreed_extra_tcp = reader.read_u8()? as usize;
    if agreed_extra_tcp >= MAX_STAGE_RAILS {
        return Err(stage_err("upstream TCP rail count exceeds limit"));
    }
    let server_challenge = reader.read_array_32()?;
    let rdma_len = reader.read_u32()? as usize;
    let rdma_bytes = reader.read_bytes(rdma_len)?;
    reader.finish()?;
    Ok((agreed_extra_tcp, server_challenge, rdma_bytes))
}

pub(super) fn encode_data_setup_confirm(
    session_key: &[u8; 32],
    client_challenge: &[u8; 32],
    server_challenge: &[u8; 32],
    rdma_active: bool,
) -> Vec<u8> {
    let flag = [u8::from(rdma_active)];
    let mac = hmac_blake2b_256_bytes(
        session_key,
        b"flare-stage-data-setup-confirm-v1",
        &[client_challenge, server_challenge, &flag],
    );
    let mut out = Vec::with_capacity(1 + 32);
    out.push(flag[0]);
    out.extend_from_slice(&mac);
    out
}

pub(super) fn decode_data_setup_confirm(
    session_key: &[u8; 32],
    client_challenge: &[u8; 32],
    server_challenge: &[u8; 32],
    body: &[u8],
) -> Result<bool> {
    if body.len() != 33 {
        return Err(stage_err("invalid stage DATA_SETUP_CONFIRM length"));
    }
    let flag = &body[..1];
    let rx_mac: &[u8; 32] = body[1..33]
        .try_into()
        .map_err(|_| stage_err("invalid stage DATA_SETUP_CONFIRM MAC length"))?;
    let expected_mac = hmac_blake2b_256_bytes(
        session_key,
        b"flare-stage-data-setup-confirm-v1",
        &[client_challenge, server_challenge, flag],
    );
    if !constant_time_eq(rx_mac, &expected_mac) {
        return Err(stage_err("stage DATA_SETUP_CONFIRM authentication failed"));
    }
    match flag[0] {
        0 => Ok(false),
        1 => Ok(true),
        other => Err(stage_err(format!(
            "invalid stage DATA_SETUP_CONFIRM flag {other}"
        ))),
    }
}

fn write_fixed_str(dst: &mut Vec<u8>, s: &str) {
    let bytes = s.as_bytes();
    let len = bytes.len().min(64);
    dst.push(len as u8);
    dst.extend_from_slice(&bytes[..len]);
}

/// Encode an authenticated disabled-RDMA setup reply shared across all builds and modes (R03).
pub(super) fn encode_rdma_reply_disabled(
    session_key: &[u8; 32],
    client_challenge: &[u8; 32],
    server_challenge: &[u8; 32],
    offer_bytes: &[u8],
    reason: &str,
) -> Vec<u8> {
    let mut out = Vec::with_capacity(2 + reason.len().min(64) + 32);
    out.push(0u8);
    write_fixed_str(&mut out, reason);
    let mac = hmac_blake2b_256_bytes(
        session_key,
        b"flare-stage-rdma-reply-v1",
        &[client_challenge, server_challenge, offer_bytes, &out],
    );
    out.extend_from_slice(&mac);
    out
}

pub(super) fn new_rail_challenge() -> Result<[u8; 32]> {
    generate_nonce()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn split_stripe_ranges_covers_contiguous_disjoint_slices() {
        assert_eq!(split_stripe_ranges(0, 2), vec![0..0]);
        assert_eq!(split_stripe_ranges(100, 1), vec![0..100]);
        assert_eq!(split_stripe_ranges(100, 2), vec![0..50, 50..100]);
        assert_eq!(split_stripe_ranges(101, 2), vec![0..50, 50..101]);

        let boundary = 146_800_640usize; // 5 * 2048 * 7168 * 2 (140 MiB)
        let two = split_stripe_ranges(boundary, 2);
        assert_eq!(two.len(), 2);
        assert_eq!(two[0].start, 0);
        assert_eq!(two[0].end, two[1].start);
        assert_eq!(two[1].end, boundary);
        assert_eq!(two[0].end % 4096, 0);
        assert_eq!(two[0].len(), boundary / 2);
    }

    #[test]
    fn rail_chunk_rejects_corrupted_seq_rail_or_length() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let tx = thread::spawn(move || {
            let mut s = listener.accept().unwrap().0;
            send_rail_chunk(&mut s, 9, 1, &[1, 2, 3, 4]).unwrap();
        });
        let mut rx = TcpStream::connect(addr).unwrap();
        let mut dst = [0u8; 4];
        let err = recv_rail_chunk(&mut rx, 8, 1, &mut dst).unwrap_err();
        assert!(err.to_string().contains("sequence mismatch"));
        tx.join().unwrap();

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let tx = thread::spawn(move || {
            let mut s = listener.accept().unwrap().0;
            send_rail_chunk(&mut s, 8, 2, &[1, 2, 3, 4]).unwrap();
        });
        let mut rx = TcpStream::connect(addr).unwrap();
        let err = recv_rail_chunk(&mut rx, 8, 1, &mut dst).unwrap_err();
        assert!(err.to_string().contains("index mismatch"));
        tx.join().unwrap();
    }

    #[test]
    fn extra_tcp_rail_auth_rejects_forged_connection() {
        let l1 = TcpListener::bind("127.0.0.1:0").unwrap();
        let a1 = l1.local_addr().unwrap();
        let key = [0x42u8; 32];
        let challenge = [0x11u8; 32];
        let stop = AtomicBool::new(false);
        let srv = thread::spawn(move || {
            accept_extra_tcp_rails(&[l1], &key, &challenge, HANDSHAKE_TIMEOUT, &stop)
        });
        let mut rogue = TcpStream::connect(a1).unwrap();
        let mut bad_hello = [0u8; 44];
        bad_hello[0..8].copy_from_slice(&RAIL_CONNECT_MAGIC);
        bad_hello[8..12].copy_from_slice(&1u32.to_le_bytes());
        bad_hello[12..44].fill(0xff);
        write_all_slices(&mut rogue, &[&bad_hello]).unwrap();
        let err = srv.join().unwrap().unwrap_err();
        assert!(err.to_string().contains("authentication failed"));
    }

    #[test]
    fn send_and_recv_striped_drain_earlier_worker_when_later_rail_exits() {
        let l0 = TcpListener::bind("127.0.0.1:0").unwrap();
        let l1 = TcpListener::bind("127.0.0.1:0").unwrap();
        let l2 = TcpListener::bind("127.0.0.1:0").unwrap();
        let a0 = l0.local_addr().unwrap();
        let a1 = l1.local_addr().unwrap();
        let a2 = l2.local_addr().unwrap();

        let peer = thread::spawn(move || {
            let p0 = l0.accept().unwrap().0;
            let mut p1 = l1.accept().unwrap().0;
            let _p2 = l2.accept().unwrap().0;

            let mut hdr = [0u8; RAIL_CHUNK_HDR_BYTES];
            read_exact_retry(&mut p1, &mut hdr).unwrap();
            let mut buf = vec![0u8; 4096];
            read_exact_retry(&mut p1, &mut buf).unwrap();

            let payload = vec![0x7au8; 4096];
            send_rail_chunk(&mut p1, 2, 1, &payload).unwrap();
            drop(p0);
        });

        let mut primary = TcpStream::connect(a0).unwrap();
        let s1 = TcpStream::connect(a1).unwrap();
        let s2 = TcpStream::connect(a2).unwrap();
        let mut transport = StripedTcpTransport::from_extra_streams(vec![s1, s2], None).unwrap();

        let worker1_entered = Arc::new(AtomicBool::new(false));
        let worker1_finished = Arc::new(AtomicBool::new(false));
        let w_entered = Arc::clone(&worker1_entered);
        let w_finished = Arc::clone(&worker1_finished);
        transport.set_test_hook(Arc::new(move |rail_idx| {
            if rail_idx == 1 {
                w_entered.store(true, Ordering::Release);
                thread::sleep(Duration::from_millis(60));
                w_finished.store(true, Ordering::Release);
            }
        }));

        // Force the SECOND worker (rail 2) to exit while worker 0 (rail 1) remains live.
        transport.simulate_worker_exit(1);

        let src = vec![0x3cu8; 12288];
        let err = transport
            .send_striped(&mut primary, 1, &src)
            .expect_err("exited second worker must fail send_striped");
        assert!(err.to_string().contains("exited unexpectedly"));
        assert!(worker1_entered.load(Ordering::Acquire));
        assert!(
            worker1_finished.load(Ordering::Acquire),
            "send_striped returned while worker 0 still held slice pointer"
        );
        drop(src);

        worker1_entered.store(false, Ordering::Release);
        worker1_finished.store(false, Ordering::Release);
        let mut dst = vec![0u8; 12288];
        let err = transport
            .recv_striped(&mut primary, 2, &mut dst)
            .expect_err("exited second worker must fail recv_striped");
        assert!(err.to_string().contains("exited unexpectedly"));
        assert!(worker1_entered.load(Ordering::Acquire));
        assert!(
            worker1_finished.load(Ordering::Acquire),
            "recv_striped returned while worker 0 still held slice pointer"
        );
        assert!(dst[4096..8192].iter().all(|&b| b == 0x7a));
        drop(dst);

        peer.join().unwrap();
    }

    #[test]
    fn data_setup_messages_reject_tampered_macs() {
        let key = [0x99u8; 32];
        let other = [0x11u8; 32];
        let c_chal = [0x22u8; 32];
        let s_chal = [0x33u8; 32];

        let mut req = encode_data_setup_req_tcp(&key, &c_chal, 1, b"offer");
        assert!(decode_data_setup_req(&other, &req).is_err());
        req[34] ^= 0x01;
        assert!(decode_data_setup_req(&key, &req).is_err());

        let ok = encode_data_setup_ok(&key, &c_chal, 1, &s_chal, b"reply");
        assert!(decode_data_setup_ok(&key, &c_chal, &ok).is_ok());
        assert!(decode_data_setup_ok(&key, &[0x44u8; 32], &ok).is_err());

        let confirm = encode_data_setup_confirm(&key, &c_chal, &s_chal, true);
        assert!(decode_data_setup_confirm(&key, &c_chal, &s_chal, &confirm).unwrap());
        assert!(decode_data_setup_confirm(&other, &c_chal, &s_chal, &confirm).is_err());
    }

    #[test]
    fn rail_worker_spawn_uses_preserved_base_allowed_cpus() {
        use super::super::numa::{
            current_thread_allowed_cpus, pin_current_thread_to_cpus, sysfs_numa_cpulist,
            target_cpus_for_numa,
        };

        let original_mask = current_thread_allowed_cpus();
        let srv_mask = original_mask.clone();
        let l0 = TcpListener::bind("127.0.0.1:0").unwrap();
        let l1 = TcpListener::bind("127.0.0.1:0").unwrap();
        let a0 = l0.local_addr().unwrap();
        let a1 = l1.local_addr().unwrap();

        let srv = thread::spawn(move || {
            let mut p0 = l0.accept().unwrap().0;
            let p1 = l1.accept().unwrap().0;
            let tr = StripedTcpTransport::from_extra_streams_with_cpus(
                vec![p1],
                Some(1),
                srv_mask.as_deref(),
            )
            .unwrap();
            let data = vec![0x6du8; 8192];
            tr.send_striped(&mut p0, 1, &data).unwrap();
        });

        let mut c0 = TcpStream::connect(a0).unwrap();
        let c1 = TcpStream::connect(a1).unwrap();
        let tr_c = StripedTcpTransport::from_extra_streams_with_cpus(
            vec![c1],
            Some(0),
            original_mask.as_deref(),
        )
        .unwrap();
        let mut rx = vec![0u8; 8192];
        tr_c.recv_striped(&mut c0, 1, &mut rx).unwrap();
        assert!(rx.iter().all(|&b| b == 0x6d));
        srv.join().unwrap();

        if let (Some(base), Some(n0), Some(n1)) = (
            original_mask.clone(),
            sysfs_numa_cpulist(0),
            sysfs_numa_cpulist(1),
        ) && pin_current_thread_to_cpus(&n0).is_ok()
        {
            assert!(
                target_cpus_for_numa(1, None).is_none(),
                "pinning coordinator to node 0 masks out node 1 without base mask"
            );
            assert_eq!(target_cpus_for_numa(1, Some(&base)).unwrap(), n1);
            let _ = pin_current_thread_to_cpus(&base);
        }
    }
}
