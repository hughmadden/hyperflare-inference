/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Rank zero's door for a core whose ranks run on separate hosts.
//!
//! Every host runs `flare run` on its own rank's file. Rank zero listens on the rendezvous address
//! and each peer knocks there with its rank, the world size and its file's export identifier; rank
//! zero admits every rank once and only from the same export. Ranks join before loading. The
//! admitted connection first carries the cache capacity every rank allocates, then the transport
//! records the ranks exchange, then confirmation that every peer connected its transport, and
//! finally the coordinated execution protocol.

use std::collections::HashMap;
use std::io::{Read, Write};
use std::net::{Shutdown, SocketAddr, TcpListener, TcpStream, ToSocketAddrs};
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicUsize, Ordering},
    mpsc,
};
use std::time::{Duration, Instant};

use super::RankStream;
use crate::{Error, ExecutionError, Result};

// Version 5 adds the pre-load automatic concurrency-cap exchange before weight loading.
const MAGIC: &[u8; 8] = b"FLARERV5";
const ADMITTED: u8 = 0;
const REFUSED: u8 = 1;
const CONNECTED: &[u8] = b"connected";
// Transport records and refusal reasons are small; a larger frame is a protocol error.
const FRAME_LIMIT: usize = 1 << 20;
const HELLO_TIMEOUT: Duration = Duration::from_secs(30);
// Post-admission capacity and transport-record exchanges span rank weight loading; keep
// bounded deadlines so a lost or stalled peer fails startup instead of hanging indefinitely.
const EXCHANGE_READ_TIMEOUT: Duration = Duration::from_secs(600);
const EXCHANGE_WRITE_TIMEOUT: Duration = Duration::from_secs(30);

fn failure(message: impl Into<String>) -> Error {
    Error::execution(ExecutionError::Worker, message)
}

fn io(context: &str, error: std::io::Error) -> Error {
    failure(format!("{context}: {error}"))
}

fn write_raw_frame(stream: &mut impl Write, bytes: &[u8]) -> Result<()> {
    stream
        .write_all(&(bytes.len() as u64).to_le_bytes())
        .and_then(|_| stream.write_all(bytes))
        .and_then(|_| stream.flush())
        .map_err(|e| io("rendezvous write failed", e))
}

fn read_raw_frame(stream: &mut impl Read, limit: usize) -> Result<Vec<u8>> {
    let mut length = [0u8; 8];
    stream
        .read_exact(&mut length)
        .map_err(|e| io("rendezvous read failed", e))?;
    let length = u64::from_le_bytes(length) as usize;
    if length > limit {
        return Err(failure("rendezvous frame exceeds its limit"));
    }
    let mut bytes = vec![0u8; length];
    stream
        .read_exact(&mut bytes)
        .map_err(|e| io("rendezvous read failed", e))?;
    Ok(bytes)
}

fn write_frame(stream: &mut RankStream, bytes: &[u8]) -> Result<()> {
    #[cfg(feature = "runtime-core")]
    if let Some(cipher) = stream.cipher_mut() {
        let sealed = cipher
            .seal(bytes)
            .map_err(|e| io("rendezvous encrypt failed", e))?;
        return write_raw_frame(stream, &sealed);
    }
    write_raw_frame(stream, bytes)
}

fn read_frame(stream: &mut RankStream) -> Result<Vec<u8>> {
    #[cfg(feature = "runtime-core")]
    if stream.is_encrypted() {
        let ciphertext = read_raw_frame(
            stream,
            FRAME_LIMIT + super::rank_stream::RankCipher::TAG_LEN,
        )?;
        let cipher = stream.cipher_mut().unwrap();
        return cipher
            .open(&ciphertext)
            .map_err(|e| io("rendezvous decrypt failed", e));
    }
    read_raw_frame(stream, FRAME_LIMIT)
}

fn hello(rank: usize, world: usize, export_id: &str) -> Vec<u8> {
    let mut bytes = MAGIC.to_vec();
    bytes.extend((world as u32).to_le_bytes());
    bytes.extend((rank as u32).to_le_bytes());
    bytes.extend(export_id.as_bytes());
    bytes
}

fn parse_hello(bytes: &[u8]) -> Option<(usize, usize, &str)> {
    let rest = bytes.strip_prefix(MAGIC.as_slice())?;
    if rest.len() < 8 {
        return None;
    }
    let world = u32::from_le_bytes(rest[..4].try_into().ok()?) as usize;
    let rank = u32::from_le_bytes(rest[4..8].try_into().ok()?) as usize;
    Some((rank, world, std::str::from_utf8(&rest[8..]).ok()?))
}

fn remaining_or_timeout(
    deadline: Instant,
    timeout: Duration,
    world: usize,
    peers: &[Option<RankStream>],
) -> Result<Duration> {
    let remaining = deadline.saturating_duration_since(Instant::now());
    if remaining.is_zero() {
        let missing: Vec<_> = (1..world).filter(|r| peers[*r].is_none()).collect();
        return Err(failure(format!(
            "ranks {missing:?} did not join within {} s",
            timeout.as_secs()
        )));
    }
    Ok(remaining)
}

#[derive(Default)]
struct InFlightAccepts {
    closed: bool,
    sockets: HashMap<u64, TcpStream>,
}

struct InFlightGuard {
    state: Arc<Mutex<InFlightAccepts>>,
    in_flight: Arc<AtomicUsize>,
    id: u64,
    active: bool,
}

impl InFlightGuard {
    fn detach(&mut self) -> bool {
        if !self.active {
            return false;
        }
        self.active = false;
        let removed = self.state.lock().unwrap().sockets.remove(&self.id).is_some();
        self.in_flight.fetch_sub(1, Ordering::Release);
        removed
    }
}

impl Drop for InFlightGuard {
    fn drop(&mut self) {
        if self.active {
            self.active = false;
            self.state.lock().unwrap().sockets.remove(&self.id);
            self.in_flight.fetch_sub(1, Ordering::Release);
        }
    }
}

struct ShutdownInFlightOnDrop(Arc<Mutex<InFlightAccepts>>);

impl Drop for ShutdownInFlightOnDrop {
    fn drop(&mut self) {
        let sockets: Vec<TcpStream> = {
            let mut state = self.0.lock().unwrap();
            state.closed = true;
            state.sockets.drain().map(|(_, s)| s).collect()
        };
        for sock in sockets {
            let _ = sock.shutdown(Shutdown::Both);
        }
    }
}

struct AcceptedHello {
    origin: SocketAddr,
    auth_rank: Option<usize>,
    bytes: Vec<u8>,
    stream: RankStream,
}

/// Admit ranks 1..world at `address`; returns their streams in rank order.
pub fn accept(
    address: &str,
    world: usize,
    export_id: &str,
    timeout: Duration,
    report: impl FnMut(usize),
) -> Result<Vec<RankStream>> {
    accept_impl(address, world, export_id, timeout, None, report)
}

/// Admit ranks 1..world at `address`, optionally requiring mutual `FLAREAU1` authentication
/// under `token` and encrypting every subsequent frame on the returned streams.
#[cfg(feature = "runtime-core")]
pub fn accept_with_token(
    address: &str,
    world: usize,
    export_id: &str,
    timeout: Duration,
    token: Option<&[u8; 32]>,
    report: impl FnMut(usize),
) -> Result<Vec<RankStream>> {
    accept_impl(address, world, export_id, timeout, token, report)
}

fn accept_impl(
    address: &str,
    world: usize,
    export_id: &str,
    timeout: Duration,
    token: Option<&[u8; 32]>,
    mut report: impl FnMut(usize),
) -> Result<Vec<RankStream>> {
    let listener =
        TcpListener::bind(address).map_err(|e| io(&format!("cannot listen on {address}"), e))?;
    listener
        .set_nonblocking(true)
        .map_err(|e| io("rendezvous listener", e))?;
    let deadline = Instant::now() + timeout;
    let mut peers: Vec<Option<RankStream>> = (0..world).map(|_| None).collect();
    let mut admitted = 0;
    let max_in_flight = world.saturating_mul(2).max(16);
    let in_flight = Arc::new(AtomicUsize::new(0));
    let in_flight_state = Arc::new(Mutex::new(InFlightAccepts::default()));
    let _cleanup = ShutdownInFlightOnDrop(Arc::clone(&in_flight_state));
    let (tx, rx) = mpsc::channel::<AcceptedHello>();
    let mut next_id = 0u64;
    let owned_token = token.copied();

    let mut handle_hello = |msg: AcceptedHello,
                            peers: &mut Vec<Option<RankStream>>,
                            admitted: &mut usize|
     -> Result<()> {
        let AcceptedHello {
            origin,
            auth_rank,
            bytes,
            mut stream,
        } = msg;
        let refusal = match parse_hello(&bytes) {
            None if bytes.starts_with(b"FLARERV") => {
                Some("incompatible rendezvous protocol; rebuild Flare on every host".to_owned())
            }
            None => Some("not a flare rank".to_owned()),
            Some((_, peer_world, _)) if peer_world != world => Some(format!(
                "its file has {peer_world} ranks, rank zero's has {world}"
            )),
            Some((_, _, peer_export)) if peer_export != export_id => {
                Some("its file comes from a different export than rank zero's".to_owned())
            }
            Some((rank, _, _)) if rank == 0 || rank >= world => {
                Some(format!("rank {rank} is invalid"))
            }
            Some((rank, _, _)) if auth_rank.is_some_and(|expected| expected != rank) => {
                Some(format!("rank {rank} does not match authenticated rank"))
            }
            Some((rank, _, _)) if peers[rank].is_some() => {
                Some(format!("rank {rank} already joined"))
            }
            Some(_) => None,
        };
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            return Ok(());
        }
        let reply_timeout = HELLO_TIMEOUT.min(remaining);
        match refusal {
            Some(reason) => {
                eprintln!("Refused a rank from {origin}: {reason}");
                let mut reply = vec![REFUSED];
                reply.extend(reason.as_bytes());
                if stream.set_write_timeout(Some(reply_timeout)).is_ok() {
                    let _ = write_frame(&mut stream, &reply);
                }
            }
            None => {
                let (rank, _, _) = parse_hello(&bytes).unwrap();
                if stream.set_write_timeout(Some(reply_timeout)).is_err()
                    || write_frame(&mut stream, &[ADMITTED]).is_err()
                {
                    eprintln!("Refused a rank from {origin}: failed to confirm admission");
                    return Ok(());
                }
                stream
                    .set_read_timeout(Some(EXCHANGE_READ_TIMEOUT))
                    .and_then(|_| stream.set_write_timeout(Some(EXCHANGE_WRITE_TIMEOUT)))
                    .map_err(|e| io("rendezvous connection", e))?;
                peers[rank] = Some(stream);
                *admitted += 1;
                report(rank);
            }
        }
        Ok(())
    };

    while admitted + 1 < world {
        remaining_or_timeout(deadline, timeout, world, &peers)?;
        while let Ok(msg) = rx.try_recv() {
            handle_hello(msg, &mut peers, &mut admitted)?;
            if admitted + 1 >= world {
                break;
            }
        }
        if admitted + 1 >= world {
            break;
        }
        let mut accepted_any = false;
        while in_flight.load(Ordering::Acquire) < max_in_flight {
            match listener.accept() {
                Ok((tcp, origin)) => {
                    accepted_any = true;
                    let Ok(clone) = tcp.try_clone() else {
                        eprintln!("Refused a rank from {origin}: could not track socket");
                        continue;
                    };
                    let id = next_id;
                    next_id = next_id.wrapping_add(1);
                    {
                        let mut state = in_flight_state.lock().unwrap();
                        if state.closed {
                            continue;
                        }
                        state.sockets.insert(id, clone);
                    }
                    in_flight.fetch_add(1, Ordering::AcqRel);
                    let mut guard = InFlightGuard {
                        state: Arc::clone(&in_flight_state),
                        in_flight: Arc::clone(&in_flight),
                        id,
                        active: true,
                    };
                    let tx = tx.clone();
                    let worker_token = owned_token;
                    std::thread::spawn(move || {
                        #[cfg(feature = "runtime-core")]
                        let mut tcp = tcp;
                        if let Err(e) = tcp
                            .set_nonblocking(false)
                            .and_then(|_| tcp.set_nodelay(true))
                        {
                            eprintln!("Refused a rank from {origin}: {e}");
                            return;
                        }
                        let remaining_total = deadline.saturating_duration_since(Instant::now());
                        if remaining_total.is_zero() {
                            return;
                        }
                        let (auth_rank, mut stream) = match worker_token {
                            Some(tok) => {
                                #[cfg(feature = "runtime-core")]
                                {
                                    let auth_timeout =
                                        super::DEFAULT_HANDSHAKE_TIMEOUT.min(remaining_total);
                                    match super::authenticate_root(
                                        &mut tcp,
                                        &tok,
                                        world,
                                        auth_timeout,
                                        false,
                                    ) {
                                        Ok((r, cipher)) => {
                                            match RankStream::from_tcp_encrypted(tcp, cipher) {
                                                Ok(stream) => (Some(r), stream),
                                                Err(e) => {
                                                    eprintln!(
                                                        "Refused a rank from {origin}: {e}"
                                                    );
                                                    return;
                                                }
                                            }
                                        }
                                        Err(e) => {
                                            eprintln!(
                                                "Refused an unauthenticated connection from {origin}: {e}"
                                            );
                                            return;
                                        }
                                    }
                                }
                                #[cfg(not(feature = "runtime-core"))]
                                {
                                    let _ = tok;
                                    unreachable!("token authentication requires runtime-core")
                                }
                            }
                            None => (None, RankStream::from(tcp)),
                        };
                        // Re-arm a fresh hello deadline after authentication succeeds so a slow
                        // handshake never squeezes the FLARERV4 hello read.
                        let remaining_after_auth =
                            deadline.saturating_duration_since(Instant::now());
                        if remaining_after_auth.is_zero() {
                            return;
                        }
                        let hello_timeout = HELLO_TIMEOUT.min(remaining_after_auth);
                        if stream
                            .set_read_timeout(Some(hello_timeout))
                            .and_then(|_| stream.set_write_timeout(Some(hello_timeout)))
                            .is_err()
                        {
                            return;
                        }
                        let Ok(bytes) = read_frame(&mut stream) else {
                            return;
                        };
                        if guard.detach() {
                            let _ = tx.send(AcceptedHello {
                                origin,
                                auth_rank,
                                bytes,
                                stream,
                            });
                        }
                    });
                }
                Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => break,
                Err(error) => return Err(io("rendezvous accept failed", error)),
            }
        }
        if !accepted_any {
            let wait = Duration::from_millis(50)
                .min(remaining_or_timeout(deadline, timeout, world, &peers)?);
            match rx.recv_timeout(wait) {
                Ok(msg) => handle_hello(msg, &mut peers, &mut admitted)?,
                Err(mpsc::RecvTimeoutError::Timeout) => {}
                Err(mpsc::RecvTimeoutError::Disconnected) => unreachable!("tx is still held"),
            }
        }
    }
    Ok(peers.into_iter().skip(1).map(Option::unwrap).collect())
}

/// Knock on rank zero's rendezvous until admitted or `timeout` passes.
pub fn knock(
    address: &str,
    rank: usize,
    world: usize,
    export_id: &str,
    timeout: Duration,
) -> Result<RankStream> {
    knock_impl(address, rank, world, export_id, timeout, None)
}

/// Knock on rank zero's rendezvous, optionally authenticating mutually under `token` and
/// encrypting every subsequent frame on the returned stream.
#[cfg(feature = "runtime-core")]
pub fn knock_with_token(
    address: &str,
    rank: usize,
    world: usize,
    export_id: &str,
    timeout: Duration,
    token: Option<&[u8; 32]>,
) -> Result<RankStream> {
    knock_impl(address, rank, world, export_id, timeout, token)
}

fn knock_impl(
    address: &str,
    rank: usize,
    world: usize,
    export_id: &str,
    timeout: Duration,
    token: Option<&[u8; 32]>,
) -> Result<RankStream> {
    let deadline = Instant::now() + timeout;
    let targets: Vec<SocketAddr> = address
        .to_socket_addrs()
        .map_err(|e| io(&format!("cannot resolve {address}"), e))?
        .collect();
    loop {
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            return Err(failure(format!(
                "rank zero did not answer at {address} within {} s",
                timeout.as_secs()
            )));
        }
        let connect_wait = Duration::from_secs(5).min(remaining);
        let attempt = targets
            .iter()
            .find_map(|target| TcpStream::connect_timeout(target, connect_wait).ok());
        if let Some(tcp) = attempt {
            #[cfg(feature = "runtime-core")]
            let mut tcp = tcp;
            if tcp.set_nodelay(true).is_err() {
                std::thread::sleep(Duration::from_millis(100).min(remaining));
                continue;
            }
            let mut stream = match token {
                Some(tok) => {
                    #[cfg(feature = "runtime-core")]
                    {
                        let auth_remaining = deadline.saturating_duration_since(Instant::now());
                        if auth_remaining.is_zero() {
                            continue;
                        }
                        let auth_timeout = super::DEFAULT_HANDSHAKE_TIMEOUT.min(auth_remaining);
                        match super::authenticate_peer(&mut tcp, tok, rank, world, auth_timeout) {
                            Ok(cipher) => RankStream::from_tcp_encrypted(tcp, cipher)
                                .map_err(|e| io("rendezvous connection", e))?,
                            Err(e)
                                if matches!(
                                    e.kind(),
                                    std::io::ErrorKind::TimedOut
                                        | std::io::ErrorKind::WouldBlock
                                        | std::io::ErrorKind::UnexpectedEof
                                        | std::io::ErrorKind::ConnectionReset
                                        | std::io::ErrorKind::BrokenPipe
                                        | std::io::ErrorKind::ConnectionAborted
                                ) =>
                            {
                                // Retry transient handshake timeouts/resets until the overall
                                // rendezvous deadline; fail fast on token/rank mismatches below.
                                let left = deadline.saturating_duration_since(Instant::now());
                                if !left.is_zero() {
                                    std::thread::sleep(Duration::from_millis(100).min(left));
                                }
                                continue;
                            }
                            Err(e) => return Err(io("rendezvous authentication failed", e)),
                        }
                    }
                    #[cfg(not(feature = "runtime-core"))]
                    {
                        let _ = tok;
                        unreachable!("token authentication requires runtime-core")
                    }
                }
                None => RankStream::from(tcp),
            };
            // Re-arm a fresh hello deadline after authentication succeeds.
            let hello_remaining = deadline.saturating_duration_since(Instant::now());
            if hello_remaining.is_zero() {
                return Err(failure("rendezvous handshake deadline expired"));
            }
            let hello_timeout = HELLO_TIMEOUT.min(hello_remaining);
            stream
                .set_read_timeout(Some(hello_timeout))
                .and_then(|_| stream.set_write_timeout(Some(hello_timeout)))
                .map_err(|e| io("rendezvous connection", e))?;
            write_frame(&mut stream, &hello(rank, world, export_id))?;
            let reply = read_frame(&mut stream)?;
            return match reply.split_first() {
                Some((&ADMITTED, [])) => {
                    stream
                        .set_read_timeout(Some(EXCHANGE_READ_TIMEOUT))
                        .and_then(|_| stream.set_write_timeout(Some(EXCHANGE_WRITE_TIMEOUT)))
                        .map_err(|e| io("rendezvous connection", e))?;
                    Ok(stream)
                }
                Some((&REFUSED, reason)) => Err(failure(format!(
                    "rank zero refused rank {rank}: {}",
                    String::from_utf8_lossy(reason)
                ))),
                _ => Err(failure("rank zero's rendezvous reply is malformed")),
            };
        }
        let left = deadline.saturating_duration_since(Instant::now());
        if left.is_zero() {
            return Err(failure(format!(
                "rank zero did not answer at {address} within {} s",
                timeout.as_secs()
            )));
        }
        std::thread::sleep(Duration::from_millis(500).min(left));
    }
}

fn encode_capacity((rows, pages): (u64, u64)) -> Vec<u8> {
    [rows.to_le_bytes(), pages.to_le_bytes()].concat()
}

fn decode_capacity(bytes: &[u8]) -> Result<(u64, u64)> {
    if bytes.len() != 16 {
        return Err(failure("rendezvous cache capacity is malformed"));
    }
    let word = |range: std::ops::Range<usize>| u64::from_le_bytes(bytes[range].try_into().unwrap());
    let capacity = (word(0..8), word(8..16));
    if capacity.0 == 0 || capacity.1 == 0 {
        return Err(failure("rank cache capacity must be positive"));
    }
    Ok(capacity)
}

/// Rank zero: agree on the continuation rows and KV pages every rank allocates, the smallest any
/// rank can back, and send them to each peer. Ranks size from their own free memory, but every
/// rank must hold the same rows and pages: rank zero's scheduler addresses all of them.
pub fn agree_capacity(peers: &mut [RankStream], local: (u64, u64)) -> Result<(u64, u64)> {
    if local.0 == 0 || local.1 == 0 {
        return Err(failure("rank cache capacity must be positive"));
    }
    let mut agreed = local;
    for peer in peers.iter_mut() {
        let (rows, pages) = decode_capacity(&read_frame(peer)?)?;
        agreed = (agreed.0.min(rows), agreed.1.min(pages));
    }
    for peer in peers.iter_mut() {
        write_frame(peer, &encode_capacity(agreed))?;
    }
    Ok(agreed)
}

/// A peer: propose the rows and pages this rank can back and receive what every rank allocates.
pub fn propose_capacity(stream: &mut RankStream, local: (u64, u64)) -> Result<(u64, u64)> {
    if local.0 == 0 || local.1 == 0 {
        return Err(failure("rank cache capacity must be positive"));
    }
    write_frame(stream, &encode_capacity(local))?;
    let agreed = decode_capacity(&read_frame(stream)?)?;
    if agreed.0 > local.0 || agreed.1 > local.1 {
        return Err(failure(
            "rank zero agreed on more cache than this rank can back",
        ));
    }
    Ok(agreed)
}

fn encode_device_pools(pools: &[u64]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(pools.len() * 8);
    for &size in pools {
        bytes.extend_from_slice(&size.to_le_bytes());
    }
    bytes
}

fn decode_device_pools(bytes: &[u8], expected_len: usize) -> Result<Vec<u64>> {
    let expected_bytes = expected_len
        .checked_mul(8)
        .ok_or_else(|| failure("rendezvous device pool count overflow"))?;
    if bytes.len() != expected_bytes {
        return Err(failure("rendezvous device pool sizes are malformed"));
    }
    Ok(bytes
        .chunks_exact(8)
        .map(|chunk| u64::from_le_bytes(chunk.try_into().unwrap()))
        .collect())
}

/// Rank zero: agree on the elementwise minimum byte size of every runtime-sized `DEVICE_POOL`
/// allocation across all ranks, then broadcast the agreed vector to each peer.
pub fn agree_device_pools(peers: &mut [RankStream], local: &[u64]) -> Result<Vec<u64>> {
    let mut agreed = local.to_vec();
    for peer in peers.iter_mut() {
        let remote = decode_device_pools(&read_frame(peer)?, local.len())?;
        for (dst, src) in agreed.iter_mut().zip(remote) {
            *dst = (*dst).min(src);
        }
    }
    let encoded = encode_device_pools(&agreed);
    for peer in peers.iter_mut() {
        write_frame(peer, &encoded)?;
    }
    Ok(agreed)
}

/// A peer: propose this rank's local `DEVICE_POOL` sizes and receive the cluster-wide minimum.
pub fn propose_device_pools(stream: &mut RankStream, local: &[u64]) -> Result<Vec<u64>> {
    write_frame(stream, &encode_device_pools(local))?;
    let agreed = decode_device_pools(&read_frame(stream)?, local.len())?;
    if agreed.iter().zip(local).any(|(&a, &l)| a > l) {
        return Err(failure(
            "rank zero agreed on a larger device pool than this rank can back",
        ));
    }
    Ok(agreed)
}

/// Rank zero: agree on the cluster-wide minimum device-VRAM KV page boundary
/// (`0..device_pages` in device memory) across all ranks, then broadcast the agreed count.
pub fn agree_device_pages(peers: &mut [RankStream], local: u64) -> Result<u64> {
    let mut agreed = local;
    for peer in peers.iter_mut() {
        let remote = decode_device_pools(&read_frame(peer)?, 1)?[0];
        agreed = agreed.min(remote);
    }
    let encoded = encode_device_pools(&[agreed]);
    for peer in peers.iter_mut() {
        write_frame(peer, &encoded)?;
    }
    Ok(agreed)
}

/// A peer: propose this rank's local device-VRAM KV page count and receive the cluster-wide minimum.
pub fn propose_device_pages(stream: &mut RankStream, local: u64) -> Result<u64> {
    write_frame(stream, &encode_device_pools(&[local]))?;
    let agreed = decode_device_pools(&read_frame(stream)?, 1)?[0];
    if agreed > local {
        return Err(failure(
            "rank zero agreed on more device KV pages than this rank can back",
        ));
    }
    Ok(agreed)
}

/// Rank zero: collect every peer's transport record and send all of them, in rank order, to each.
pub fn share_records(peers: &mut [RankStream], local: Vec<u8>) -> Result<Vec<Vec<u8>>> {
    let mut records = vec![local];
    for peer in peers.iter_mut() {
        records.push(read_frame(peer)?);
    }
    let encoded = encode(&records);
    for peer in peers.iter_mut() {
        write_frame(peer, &encoded)?;
    }
    Ok(records)
}

/// Rank zero: like [`share_records`], with a different rank-zero record for each peer.
///
/// `local` holds one entry per rank: entry zero is rank zero's own record, and
/// entry `i + 1` is the record sent to peer `i`. A record that names an address
/// can therefore name the address that peer reaches rank zero on.
pub fn share_records_each(peers: &mut [RankStream], local: Vec<Vec<u8>>) -> Result<Vec<Vec<u8>>> {
    if local.len() != peers.len() + 1 {
        return Err(failure("rank zero prepared records for a different world"));
    }
    let mut records = vec![local[0].clone()];
    for peer in peers.iter_mut() {
        records.push(read_frame(peer)?);
    }
    for (index, peer) in peers.iter_mut().enumerate() {
        let mut for_peer = records.clone();
        for_peer[0] = local[index + 1].clone();
        write_frame(peer, &encode(&for_peer))?;
    }
    Ok(records)
}

/// A peer: send this rank's transport record and receive every rank's.
pub fn exchange_record(
    stream: &mut RankStream,
    local: &[u8],
    world: usize,
) -> Result<Vec<Vec<u8>>> {
    write_frame(stream, local)?;
    let records = decode(&read_frame(stream)?)?;
    if records.len() != world {
        return Err(failure(
            "rank zero sent transport records for a different world",
        ));
    }
    Ok(records)
}

/// A peer: confirm that its transport is connected; no graph runs until every rank did.
pub fn report_connected(stream: &mut RankStream) -> Result<()> {
    write_frame(stream, CONNECTED)
}

/// Rank zero: wait for every peer's transport.
pub fn await_connected(peers: &mut [RankStream]) -> Result<()> {
    for (index, peer) in peers.iter_mut().enumerate() {
        if read_frame(peer)? != CONNECTED {
            return Err(failure(format!(
                "rank {} did not connect its transport",
                index + 1
            )));
        }
    }
    Ok(())
}

fn encode(records: &[Vec<u8>]) -> Vec<u8> {
    let mut bytes = Vec::new();
    for record in records {
        bytes.extend((record.len() as u64).to_le_bytes());
        bytes.extend(record);
    }
    bytes
}

fn decode(mut bytes: &[u8]) -> Result<Vec<Vec<u8>>> {
    let mut records = Vec::new();
    while !bytes.is_empty() {
        let (length, rest) = bytes
            .split_first_chunk::<8>()
            .ok_or_else(|| failure("truncated transport records"))?;
        let length = u64::from_le_bytes(*length) as usize;
        if rest.len() < length {
            return Err(failure("truncated transport records"));
        }
        records.push(rest[..length].to_vec());
        bytes = &rest[length..];
    }
    Ok(records)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ranks_join_once_from_one_export_and_exchange_records() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap().to_string();
        drop(listener);
        let zero = {
            let address = address.clone();
            std::thread::spawn(move || {
                let mut peers =
                    accept(&address, 3, "export-a", Duration::from_secs(20), |_| {}).unwrap();
                let capacity = agree_capacity(&mut peers, (54, 4096)).unwrap();
                let records = share_records(&mut peers, b"zero".to_vec()).unwrap();
                await_connected(&mut peers).unwrap();
                (capacity, records)
            })
        };
        // A rank from another export is refused, then the real ranks join out of order.
        match knock(&address, 1, 3, "export-b", Duration::from_secs(20)) {
            Err(error) => assert!(error.to_string().contains("different export"), "{error}"),
            Ok(_) => panic!("a rank from another export joined"),
        }
        let joins: Vec<_> = [2usize, 1]
            .into_iter()
            .map(|rank| {
                let address = address.clone();
                std::thread::spawn(move || {
                    let mut stream =
                        knock(&address, rank, 3, "export-a", Duration::from_secs(20)).unwrap();
                    // Every rank allocates the fewest rows and pages any rank can back.
                    let local = [(0, 0), (50, 4352), (60, 3840)][rank];
                    let capacity = propose_capacity(&mut stream, local).unwrap();
                    let records =
                        exchange_record(&mut stream, format!("rank{rank}").as_bytes(), 3).unwrap();
                    report_connected(&mut stream).unwrap();
                    (capacity, records)
                })
            })
            .collect();
        let expected: Vec<Vec<u8>> = vec![b"zero".to_vec(), b"rank1".to_vec(), b"rank2".to_vec()];
        assert_eq!(zero.join().unwrap(), ((50, 3840), expected.clone()));
        for join in joins {
            assert_eq!(join.join().unwrap(), ((50, 3840), expected.clone()));
        }
    }

    #[test]
    fn a_peer_refuses_more_cache_than_it_can_back() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap().to_string();
        drop(listener);
        let zero = {
            let address = address.clone();
            std::thread::spawn(move || {
                let mut peers =
                    accept(&address, 2, "export", Duration::from_secs(20), |_| {}).unwrap();
                // A corrupted rank zero answers with more than the peer proposed.
                let _ = read_frame(&mut peers[0]).unwrap();
                write_frame(&mut peers[0], &encode_capacity((64, 4096))).unwrap();
            })
        };
        let mut stream = knock(&address, 1, 2, "export", Duration::from_secs(20)).unwrap();
        let error = propose_capacity(&mut stream, (54, 4096)).unwrap_err();
        assert!(error.to_string().contains("more cache"), "{error}");
        zero.join().unwrap();
    }

    #[test]
    fn cache_negotiation_rejects_malformed_or_invalid_limits() {
        use super::super::rank_stream::test_pair;

        for capacity in [(81, 100), (80, 101), (0, 100), (80, 0)] {
            let (mut root, mut peer) = test_pair().unwrap();
            let sender = std::thread::spawn(move || {
                assert_eq!(
                    decode_capacity(&read_frame(&mut root).unwrap()).unwrap(),
                    (80, 100)
                );
                write_frame(&mut root, &encode_capacity(capacity)).unwrap();
            });
            assert!(propose_capacity(&mut peer, (80, 100)).is_err());
            sender.join().unwrap();
        }
        for capacity in [(0, 100), (80, 0)] {
            assert!(agree_capacity(&mut [], capacity).is_err());
            let (_root, mut peer) = test_pair().unwrap();
            assert!(propose_capacity(&mut peer, capacity).is_err());
        }
        assert!(decode_capacity(&[0; 15]).is_err());
        assert!(decode_capacity(&[0; 17]).is_err());
    }

    #[test]
    fn rendezvous_version_matches_the_capacity_and_fabric_exchange() {
        assert_eq!(
            parse_hello(&hello(1, 2, "export-a")),
            Some((1, 2, "export-a"))
        );
        for version in [b"FLARERV1", b"FLARERV2", b"FLARERV3", b"FLARERV4"] {
            let mut old = hello(1, 2, "export-a");
            old[..8].copy_from_slice(version);
            assert!(parse_hello(&old).is_none());
        }
    }

    #[test]
    fn admitted_streams_keep_bounded_read_and_write_timeouts() {
        let probe = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = probe.local_addr().unwrap().to_string();
        drop(probe);
        let target = address.clone();
        let peer = std::thread::spawn(move || {
            knock(&target, 1, 2, "export-timeout", Duration::from_secs(5)).unwrap()
        });
        let accepted = accept(&address, 2, "export-timeout", Duration::from_secs(5), |_| {}).unwrap();
        let peer_stream = peer.join().unwrap();
        for stream in [&accepted[0], &peer_stream] {
            let RankStream::Tcp(tcp) = stream else {
                panic!("expected TCP rendezvous stream");
            };
            assert_eq!(tcp.read_timeout().unwrap(), Some(EXCHANGE_READ_TIMEOUT));
            assert_eq!(tcp.write_timeout().unwrap(), Some(EXCHANGE_WRITE_TIMEOUT));
        }

        // Verify a stalled peer fails exchange cleanly once the stream read deadline elapses.
        let (mut root, _silent_peer) = super::super::rank_stream::test_pair().unwrap();
        root.set_read_timeout(Some(Duration::from_millis(50))).unwrap();
        let error = agree_capacity(std::slice::from_mut(&mut root), (80, 100))
            .err()
            .expect("stalled peer must time out instead of hanging");
        assert!(error.to_string().contains("rendezvous read failed"), "{error}");
    }

    #[test]
    fn device_pools_agree_on_elementwise_minimum_and_reject_oversize_or_mismatch() {
        use super::super::rank_stream::test_pair;

        // 3-rank agreement takes elementwise minimum across all pools, including zero sizes.
        let (r0_p1, mut p1) = test_pair().unwrap();
        let (r0_p2, mut p2) = test_pair().unwrap();
        let mut peers = vec![r0_p1, r0_p2];
        let zero = std::thread::spawn(move || {
            agree_device_pools(&mut peers, &[64 << 30, 8 << 30, 0]).unwrap()
        });
        let h1 = std::thread::spawn(move || {
            propose_device_pools(&mut p1, &[48 << 30, 12 << 30, 4 << 30]).unwrap()
        });
        let h2 = std::thread::spawn(move || {
            propose_device_pools(&mut p2, &[56 << 30, 6 << 30, 0]).unwrap()
        });
        let expected = vec![48 << 30, 6 << 30, 0];
        assert_eq!(zero.join().unwrap(), expected);
        assert_eq!(h1.join().unwrap(), expected);
        assert_eq!(h2.join().unwrap(), expected);

        // Peer rejects rank-zero answer exceeding what the peer proposed.
        let (mut root, mut peer) = test_pair().unwrap();
        let sender = std::thread::spawn(move || {
            let _ = read_frame(&mut root).unwrap();
            write_frame(&mut root, &encode_device_pools(&[64 << 30])).unwrap();
        });
        let err = propose_device_pools(&mut peer, &[32 << 30]).unwrap_err();
        assert!(err.to_string().contains("larger device pool"), "{err}");
        sender.join().unwrap();

        // Rank zero rejects mismatched pool vector length.
        let (mut root, mut peer) = test_pair().unwrap();
        let sender = std::thread::spawn(move || {
            write_frame(&mut peer, &encode_device_pools(&[16 << 30, 8 << 30])).unwrap();
        });
        let err = agree_device_pools(std::slice::from_mut(&mut root), &[16 << 30]).unwrap_err();
        assert!(err.to_string().contains("malformed"), "{err}");
        sender.join().unwrap();
    }

    #[test]
    fn device_pages_agree_on_cluster_minimum_and_reject_oversize() {
        use super::super::rank_stream::test_pair;

        let (r0_p1, mut p1) = test_pair().unwrap();
        let (r0_p2, mut p2) = test_pair().unwrap();
        let mut peers = vec![r0_p1, r0_p2];
        let zero = std::thread::spawn(move || agree_device_pages(&mut peers, 1024).unwrap());
        let h1 = std::thread::spawn(move || propose_device_pages(&mut p1, 640).unwrap());
        let h2 = std::thread::spawn(move || propose_device_pages(&mut p2, 896).unwrap());
        assert_eq!(zero.join().unwrap(), 640);
        assert_eq!(h1.join().unwrap(), 640);
        assert_eq!(h2.join().unwrap(), 640);

        let (mut root, mut peer) = test_pair().unwrap();
        let sender = std::thread::spawn(move || {
            let _ = read_frame(&mut root).unwrap();
            write_frame(&mut root, &encode_device_pools(&[900])).unwrap();
        });
        let err = propose_device_pages(&mut peer, 640).unwrap_err();
        assert!(err.to_string().contains("more device KV pages"), "{err}");
        sender.join().unwrap();
    }

    #[cfg(feature = "runtime-core")]
    #[test]
    fn authenticated_rendezvous_drops_bad_probes_and_encrypts_exchanges() {
        let token = [0x11u8; 32];
        let wrong_token = [0x22u8; 32];
        let probe = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = probe.local_addr().unwrap().to_string();
        drop(probe);

        let root_addr = address.clone();
        let zero = std::thread::spawn(move || {
            let mut peers = accept_with_token(
                &root_addr,
                2,
                "export-auth",
                Duration::from_secs(10),
                Some(&token),
                |_| {},
            )
            .unwrap();
            assert!(peers[0].is_encrypted());
            let capacity = agree_capacity(&mut peers, (64, 4096)).unwrap();
            let records = share_records(&mut peers, b"root-rec".to_vec()).unwrap();
            await_connected(&mut peers).unwrap();
            (capacity, records)
        });

        // Wrong-token probe is refused without aborting rank zero's listener.
        let deadline = Instant::now() + Duration::from_secs(5);
        while TcpStream::connect(&address).is_err() {
            assert!(Instant::now() < deadline, "listener never opened");
            std::thread::sleep(Duration::from_millis(10));
        }
        assert!(
            knock_with_token(
                &address,
                1,
                2,
                "export-auth",
                Duration::from_secs(2),
                Some(&wrong_token),
            )
            .is_err()
        );

        // Hold a silent TCP probe open before the real peer knocks; concurrent handshakes must
        // admit the legitimate peer promptly instead of blocking for DEFAULT_HANDSHAKE_TIMEOUT.
        let silent_probe = TcpStream::connect(&address).unwrap();

        let started = Instant::now();
        let mut peer_stream = knock_with_token(
            &address,
            1,
            2,
            "export-auth",
            Duration::from_secs(10),
            Some(&token),
        )
        .unwrap();
        assert!(
            started.elapsed() < Duration::from_secs(3),
            "silent TCP probe head-of-line blocked legitimate peer: {:?}",
            started.elapsed()
        );
        drop(silent_probe);
        assert!(peer_stream.is_encrypted());
        let peer_capacity = propose_capacity(&mut peer_stream, (48, 2048)).unwrap();
        let peer_records = exchange_record(&mut peer_stream, b"peer-rec", 2).unwrap();
        report_connected(&mut peer_stream).unwrap();

        let expected = vec![b"root-rec".to_vec(), b"peer-rec".to_vec()];
        assert_eq!(zero.join().unwrap(), ((48, 2048), expected.clone()));
        assert_eq!(peer_capacity, (48, 2048));
        assert_eq!(peer_records, expected);
    }
}
