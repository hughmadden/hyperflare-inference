/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! High-throughput multi-rail TCP striping, socket tuning, and negotiated stage data planes.

use std::net::{SocketAddr, TcpListener, TcpStream};
use std::ops::Range;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use crate::Result;

use super::numa::pin_current_thread_to_numa;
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

impl TcpRailWorker {
    fn spawn(rail_index: u32, mut stream: TcpStream, numa_node: Option<usize>) -> Result<Self> {
        configure_data_socket(&stream)?;
        stream.set_read_timeout(Some(STEP_TIMEOUT)).map_err(io_err)?;
        stream.set_write_timeout(Some(STEP_TIMEOUT)).map_err(io_err)?;
        let (tx, rx) = mpsc::sync_channel::<RailWork>(1);
        let join = thread::Builder::new()
            .name(format!("stage-tcp-rail-{rail_index}"))
            .spawn(move || {
                if let Some(node) = numa_node {
                    let _ = pin_current_thread_to_numa(node);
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

/// Persistent worker pool owning extra authenticated TCP rails (`1..R`) alongside primary `stream_0`.
pub(super) struct StripedTcpTransport {
    workers: Vec<TcpRailWorker>,
}

impl StripedTcpTransport {
    pub(super) fn from_extra_streams(
        streams: Vec<TcpStream>,
        numa_node: Option<usize>,
    ) -> Result<Self> {
        let mut workers = Vec::with_capacity(streams.len());
        for (i, stream) in streams.into_iter().enumerate() {
            workers.push(TcpRailWorker::spawn((i + 1) as u32, stream, numa_node)?);
        }
        Ok(Self { workers })
    }

    pub(super) fn total_rails(&self) -> usize {
        1 + self.workers.len()
    }

    pub(super) fn send_striped(
        &self,
        primary: &mut TcpStream,
        seq: u64,
        payload: &[u8],
    ) -> Result<()> {
        let total = self.total_rails();
        let ranges = split_stripe_ranges(payload.len(), total);
        let mut replies = Vec::with_capacity(self.workers.len());
        for (idx, worker) in self.workers.iter().enumerate() {
            let r = idx + 1;
            let slice = &payload[ranges[r].clone()];
            let (reply_tx, reply_rx) = mpsc::sync_channel(1);
            worker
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
                .map_err(|_| stage_err("stage TCP rail worker exited unexpectedly"))?;
            replies.push(reply_rx);
        }
        let mut outcome = send_rail_chunk(primary, seq, 0, &payload[ranges[0].clone()]);
        for rx in replies {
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
        let mut replies = Vec::with_capacity(self.workers.len());
        for (idx, worker) in self.workers.iter().enumerate() {
            let r = idx + 1;
            let range = &ranges[r];
            let chunk_len = range.end - base;
            let (chunk, next_rest) = rest.split_at_mut(chunk_len);
            rest = next_rest;
            base = range.end;
            let (reply_tx, reply_rx) = mpsc::sync_channel(1);
            worker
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
                .map_err(|_| stage_err("stage TCP rail worker exited unexpectedly"))?;
            replies.push(reply_rx);
        }
        let mut outcome = recv_rail_chunk(primary, seq, 0, first_slice);
        for rx in replies {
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

pub(super) fn encode_data_setup_req_tcp(extra_tcp_rails: usize, rdma_payload: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(1 + 4 + rdma_payload.len());
    out.push(extra_tcp_rails as u8);
    write_u32(&mut out, rdma_payload.len() as u32);
    out.extend_from_slice(rdma_payload);
    out
}

pub(super) fn decode_data_setup_req(body: &[u8]) -> Result<(usize, &[u8])> {
    let mut reader = SliceReader::new(body);
    let extra_tcp_rails = reader.read_u8()? as usize;
    if extra_tcp_rails >= MAX_STAGE_RAILS {
        return Err(stage_err("requested TCP rails exceed limit"));
    }
    let rdma_len = reader.read_u32()? as usize;
    let rdma_bytes = reader.read_bytes(rdma_len)?;
    reader.finish()?;
    Ok((extra_tcp_rails, rdma_bytes))
}

pub(super) fn encode_data_setup_ok(
    agreed_extra_tcp: usize,
    challenge: &[u8; 32],
    rdma_payload: &[u8],
) -> Vec<u8> {
    let mut out = Vec::with_capacity(1 + 32 + 4 + rdma_payload.len());
    out.push(agreed_extra_tcp as u8);
    out.extend_from_slice(challenge);
    write_u32(&mut out, rdma_payload.len() as u32);
    out.extend_from_slice(rdma_payload);
    out
}

pub(super) fn decode_data_setup_ok(body: &[u8]) -> Result<(usize, [u8; 32], &[u8])> {
    let mut reader = SliceReader::new(body);
    let agreed_extra_tcp = reader.read_u8()? as usize;
    if agreed_extra_tcp >= MAX_STAGE_RAILS {
        return Err(stage_err("upstream TCP rail count exceeds limit"));
    }
    let challenge = reader.read_array_32()?;
    let rdma_len = reader.read_u32()? as usize;
    let rdma_bytes = reader.read_bytes(rdma_len)?;
    reader.finish()?;
    Ok((agreed_extra_tcp, challenge, rdma_bytes))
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
}
