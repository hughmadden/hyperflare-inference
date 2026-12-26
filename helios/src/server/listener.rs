/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

use axum::{Router, serve::Listener};
use hyper_util::{
    rt::{TokioExecutor, TokioIo, TokioTimer},
    server::conn::auto,
    service::TowerToHyperService,
};
use std::{
    future::Future,
    io::{self, IoSlice},
    net::SocketAddr,
    pin::Pin,
    sync::Arc,
    task::{Context, Poll},
    time::Duration,
};
use tokio::{
    io::{AsyncRead, AsyncReadExt, AsyncWrite, ReadBuf},
    net::{TcpListener, TcpStream},
    sync::{OwnedSemaphorePermit, Semaphore, watch},
    time::Sleep,
};

/// Maximum time allowed for an HTTP/1.1 client to transmit complete request headers
/// (applies to initial protocol detection, initial headers, and idle keep-alive intervals).
pub(super) const HEADER_READ_TIMEOUT: Duration = Duration::from_secs(15);

/// Interval between server-initiated HTTP/2 PING frames on idle connections.
pub(super) const HTTP2_KEEP_ALIVE_INTERVAL: Duration = Duration::from_secs(30);

/// Maximum time an HTTP/2 peer may take to acknowledge a server PING frame before closing.
pub(super) const HTTP2_KEEP_ALIVE_TIMEOUT: Duration = Duration::from_secs(15);

/// Maximum concurrent HTTP/2 streams per connection (N3).
pub(super) const HTTP2_MAX_CONCURRENT_STREAMS: u32 = 64;
const H2_PREFACE: &[u8; 24] = b"PRI * HTTP/2.0\r\n\r\nSM\r\n\r\n";

#[cfg(test)]
const DEFAULT_MAX_CONNECTIONS: usize = 256;

/// Bounds how long a socket write or shutdown may remain `Poll::Pending`
/// without making forward progress before aborting the connection.
pub(super) const DEFAULT_WRITE_TIMEOUT: Duration = Duration::from_secs(60);

#[cfg(target_os = "linux")]
const TCP_KEEPALIVE_IDLE_SECS: libc::c_int = 30;
#[cfg(target_os = "linux")]
const TCP_KEEPALIVE_INTERVAL_SECS: libc::c_int = 10;
#[cfg(target_os = "linux")]
const TCP_KEEPALIVE_PROBES: libc::c_int = 3;

#[cfg(unix)]
fn set_sockopt<T>(
    fd: libc::c_int,
    level: libc::c_int,
    name: libc::c_int,
    value: T,
) -> io::Result<()> {
    // SAFETY: `fd` is an open socket descriptor and `value` has the exact C
    // option type and size expected by `setsockopt` for `(level, name)`.
    let rc = unsafe {
        libc::setsockopt(
            fd,
            level,
            name,
            std::ptr::from_ref(&value).cast(),
            size_of::<T>() as libc::socklen_t,
        )
    };
    if rc == 0 {
        Ok(())
    } else {
        Err(io::Error::last_os_error())
    }
}

fn configure_tcp_timeouts(stream: &TcpStream, write_timeout: Duration) -> io::Result<()> {
    #[cfg(unix)]
    {
        use std::os::fd::AsRawFd;
        let fd = stream.as_raw_fd();
        let mut first_error = None;
        let mut apply = |result: io::Result<()>| {
            if let Err(error) = result {
                first_error.get_or_insert(error);
            }
        };
        apply(set_sockopt(
            fd,
            libc::SOL_SOCKET,
            libc::SO_KEEPALIVE,
            1 as libc::c_int,
        ));
        #[cfg(target_os = "linux")]
        {
            apply(set_sockopt(
                fd,
                libc::IPPROTO_TCP,
                libc::TCP_KEEPIDLE,
                TCP_KEEPALIVE_IDLE_SECS,
            ));
            apply(set_sockopt(
                fd,
                libc::IPPROTO_TCP,
                libc::TCP_KEEPINTVL,
                TCP_KEEPALIVE_INTERVAL_SECS,
            ));
            apply(set_sockopt(
                fd,
                libc::IPPROTO_TCP,
                libc::TCP_KEEPCNT,
                TCP_KEEPALIVE_PROBES,
            ));
            // Zero disables `TCP_USER_TIMEOUT`; clamp sub-millisecond durations to 1 ms.
            let timeout_ms = write_timeout.as_millis().clamp(1, u32::MAX as u128) as libc::c_uint;
            apply(set_sockopt(
                fd,
                libc::IPPROTO_TCP,
                libc::TCP_USER_TIMEOUT,
                timeout_ms,
            ));
        }
        #[cfg(not(target_os = "linux"))]
        let _ = write_timeout;
        if let Some(error) = first_error {
            return Err(error);
        }
    }
    #[cfg(not(unix))]
    {
        let _ = (stream, write_timeout);
    }
    Ok(())
}

pub(super) struct TrackedStream {
    inner: TcpStream,
    peer: SocketAddr,
    log_to_stderr: bool,
    write_timeout: Duration,
    write_deadline: Option<Pin<Box<Sleep>>>,
    timed_out: bool,
    _permit: OwnedSemaphorePermit,
}

impl TrackedStream {
    #[cfg(test)]
    pub(super) fn nodelay(&self) -> io::Result<bool> {
        self.inner.nodelay()
    }

    #[cfg(all(test, unix))]
    pub(super) fn raw_fd(&self) -> libc::c_int {
        use std::os::fd::AsRawFd;
        self.inner.as_raw_fd()
    }

    fn write_timeout_error() -> io::Error {
        io::Error::new(io::ErrorKind::TimedOut, "HTTP response write timed out")
    }

    fn finish_write_poll<T>(
        &mut self,
        cx: &mut Context<'_>,
        result: Poll<io::Result<T>>,
        made_progress: bool,
    ) -> Poll<io::Result<T>> {
        match result {
            Poll::Ready(Ok(value)) => {
                if made_progress {
                    self.write_deadline = None;
                }
                Poll::Ready(Ok(value))
            }
            Poll::Ready(Err(error)) => {
                self.write_deadline = None;
                Poll::Ready(Err(error))
            }
            Poll::Pending => {
                let deadline = self
                    .write_deadline
                    .get_or_insert_with(|| Box::pin(tokio::time::sleep(self.write_timeout)));
                if deadline.as_mut().poll(cx).is_ready() {
                    self.write_deadline = None;
                    if !self.timed_out {
                        self.timed_out = true;
                        if self.log_to_stderr {
                            eprintln!(
                                "closing stalled HTTP connection to {}: response write made no progress for {}s",
                                self.peer,
                                self.write_timeout.as_secs()
                            );
                        }
                    }
                    return Poll::Ready(Err(Self::write_timeout_error()));
                }
                Poll::Pending
            }
        }
    }
}

impl AsyncRead for TrackedStream {
    fn poll_read(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &mut ReadBuf<'_>,
    ) -> Poll<io::Result<()>> {
        Pin::new(&mut self.inner).poll_read(cx, buf)
    }
}

impl AsyncWrite for TrackedStream {
    fn poll_write(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &[u8],
    ) -> Poll<io::Result<usize>> {
        if self.timed_out {
            return Poll::Ready(Err(Self::write_timeout_error()));
        }
        let result = Pin::new(&mut self.inner).poll_write(cx, buf);
        let made_progress = matches!(&result, Poll::Ready(Ok(n)) if *n > 0);
        self.finish_write_poll(cx, result, made_progress)
    }

    fn poll_write_vectored(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        bufs: &[IoSlice<'_>],
    ) -> Poll<io::Result<usize>> {
        if self.timed_out {
            return Poll::Ready(Err(Self::write_timeout_error()));
        }
        let result = Pin::new(&mut self.inner).poll_write_vectored(cx, bufs);
        let made_progress = matches!(&result, Poll::Ready(Ok(n)) if *n > 0);
        self.finish_write_poll(cx, result, made_progress)
    }

    fn is_write_vectored(&self) -> bool {
        self.inner.is_write_vectored()
    }

    fn poll_flush(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        if self.timed_out {
            return Poll::Ready(Err(Self::write_timeout_error()));
        }
        let result = Pin::new(&mut self.inner).poll_flush(cx);
        self.finish_write_poll(cx, result, false)
    }

    fn poll_shutdown(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        if self.timed_out {
            return Poll::Ready(Err(Self::write_timeout_error()));
        }
        let result = Pin::new(&mut self.inner).poll_shutdown(cx);
        self.finish_write_poll(cx, result, true)
    }
}

pub(super) struct HttpListener {
    listener: TcpListener,
    log_to_stderr: bool,
    connections: Arc<Semaphore>,
    write_timeout: Duration,
    header_read_timeout: Duration,
    http2_keep_alive_interval: Duration,
    http2_keep_alive_timeout: Duration,
}

impl HttpListener {
    #[cfg(test)]
    pub(super) fn new(listener: TcpListener) -> Self {
        Self::with_limits(listener, true, DEFAULT_MAX_CONNECTIONS)
    }

    pub(super) fn with_limits(
        listener: TcpListener,
        log_to_stderr: bool,
        max_connections: usize,
    ) -> Self {
        Self::with_timeout(
            listener,
            log_to_stderr,
            max_connections,
            HEADER_READ_TIMEOUT,
        )
    }

    pub(super) fn with_timeout(
        listener: TcpListener,
        log_to_stderr: bool,
        max_connections: usize,
        header_read_timeout: Duration,
    ) -> Self {
        Self {
            listener,
            log_to_stderr,
            connections: Arc::new(Semaphore::new(max_connections.max(1))),
            write_timeout: DEFAULT_WRITE_TIMEOUT,
            header_read_timeout,
            http2_keep_alive_interval: HTTP2_KEEP_ALIVE_INTERVAL,
            http2_keep_alive_timeout: HTTP2_KEEP_ALIVE_TIMEOUT,
        }
    }

    #[cfg(test)]
    pub(super) fn with_write_timeout(mut self, write_timeout: Duration) -> Self {
        self.write_timeout = write_timeout;
        self
    }

    #[cfg(test)]
    pub(super) fn with_http2_keep_alive(
        mut self,
        interval: Duration,
        timeout: Duration,
    ) -> Self {
        self.http2_keep_alive_interval = interval;
        self.http2_keep_alive_timeout = timeout;
        self
    }
}

/// Peer socket address extracted via Axum `ConnectInfo<PeerAddr>` for `HttpListener` connections.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct PeerAddr(pub SocketAddr);

impl axum::extract::connect_info::Connected<axum::serve::IncomingStream<'_, HttpListener>>
    for PeerAddr
{
    fn connect_info(stream: axum::serve::IncomingStream<'_, HttpListener>) -> Self {
        Self(*stream.remote_addr())
    }
}

impl Listener for HttpListener {
    type Io = TrackedStream;
    type Addr = SocketAddr;

    async fn accept(&mut self) -> (Self::Io, Self::Addr) {
        loop {
            let permit = self
                .connections
                .clone()
                .acquire_owned()
                .await
                .expect("HTTP connection semaphore is never closed while listening");
            let (stream, peer) = Listener::accept(&mut self.listener).await;
            match stream.set_nodelay(true) {
                Ok(()) => {
                    if let Err(error) = configure_tcp_timeouts(&stream, self.write_timeout)
                        && self.log_to_stderr
                    {
                        eprintln!(
                            "warning: HTTP connection from {peer}: cannot configure TCP timeouts: {error}"
                        );
                    }
                    return (
                        TrackedStream {
                            inner: stream,
                            peer,
                            log_to_stderr: self.log_to_stderr,
                            write_timeout: self.write_timeout,
                            write_deadline: None,
                            timed_out: false,
                            _permit: permit,
                        },
                        peer,
                    );
                }
                Err(error) => {
                    if self.log_to_stderr {
                        eprintln!(
                            "rejecting HTTP connection from {peer}: cannot set TCP_NODELAY: {error}"
                        );
                    }
                }
            }
        }
    }

    fn local_addr(&self) -> io::Result<Self::Addr> {
        self.listener.local_addr()
    }
}

/// Replays bytes already read during bounded HTTP/1.1 vs HTTP/2 protocol detection
/// before delegating subsequent reads and all writes to the underlying `TrackedStream`.
struct PrefixedStream {
    prefix: [u8; H2_PREFACE.len()],
    offset: usize,
    len: usize,
    inner: TrackedStream,
}

impl AsyncRead for PrefixedStream {
    fn poll_read(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &mut ReadBuf<'_>,
    ) -> Poll<io::Result<()>> {
        if self.offset < self.len {
            let remaining = self.len - self.offset;
            let to_copy = remaining.min(buf.remaining());
            buf.put_slice(&self.prefix[self.offset..self.offset + to_copy]);
            self.offset += to_copy;
            return Poll::Ready(Ok(()));
        }
        Pin::new(&mut self.inner).poll_read(cx, buf)
    }
}

impl AsyncWrite for PrefixedStream {
    fn poll_write(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &[u8],
    ) -> Poll<io::Result<usize>> {
        Pin::new(&mut self.inner).poll_write(cx, buf)
    }

    fn poll_write_vectored(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        bufs: &[IoSlice<'_>],
    ) -> Poll<io::Result<usize>> {
        Pin::new(&mut self.inner).poll_write_vectored(cx, bufs)
    }

    fn is_write_vectored(&self) -> bool {
        self.inner.is_write_vectored()
    }

    fn poll_flush(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        Pin::new(&mut self.inner).poll_flush(cx)
    }

    fn poll_shutdown(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        Pin::new(&mut self.inner).poll_shutdown(cx)
    }
}

/// Reads initial bytes up to the 24-byte HTTP/2 prior-knowledge preface within `timeout`
/// so 0-byte or partial-preface stalled sockets cannot bypass `header_read_timeout` while
/// `hyper_util::server::conn::auto` waits to detect HTTP/1.1 vs HTTP/2.
async fn read_protocol_preface(
    mut stream: TrackedStream,
    timeout: Duration,
    close_rx: &mut watch::Receiver<()>,
) -> Option<PrefixedStream> {
    let mut prefix = [0u8; H2_PREFACE.len()];
    let mut len = 0usize;
    let deadline = tokio::time::Instant::now() + timeout;
    while len < H2_PREFACE.len() {
        let read = tokio::select! {
            _ = close_rx.changed() => return None,
            _ = tokio::time::sleep_until(deadline) => return None,
            result = stream.read(&mut prefix[len..]) => result,
        };
        let Ok(n) = read else {
            return None;
        };
        if n == 0 {
            return None;
        }
        len += n;
        if !H2_PREFACE.starts_with(&prefix[..len]) {
            break;
        }
    }
    Some(PrefixedStream {
        prefix,
        offset: 0,
        len,
        inner: stream,
    })
}

/// Serves an Axum `Router` over `HttpListener` with automatic HTTP/1.1 and HTTP/2
/// multiplexing (supporting single-port REST, SSE, WebSocket upgrades, and gRPC).
///
/// Enforces bounded initial protocol detection and HTTP/1.1 `header_read_timeout`
/// (Item 6), HTTP/2 PING keep-alive deadlines, per-connection HTTP/2
/// `max_concurrent_streams` (N3), and `ConnectInfo<SocketAddr>` peer propagation.
pub(super) async fn serve_http<F>(
    mut listener: HttpListener,
    router: Router,
    shutdown: F,
) -> io::Result<()>
where
    F: Future<Output = ()> + Send,
{
    let (close_tx, close_rx) = watch::channel(());
    let mut shutdown = std::pin::pin!(shutdown);
    let header_read_timeout = listener.header_read_timeout;
    let mut builder = auto::Builder::new(TokioExecutor::new());
    builder
        .http1()
        .timer(TokioTimer::new())
        .header_read_timeout(header_read_timeout);
    builder
        .http2()
        .timer(TokioTimer::new())
        .keep_alive_interval(listener.http2_keep_alive_interval)
        .keep_alive_timeout(listener.http2_keep_alive_timeout)
        .max_concurrent_streams(HTTP2_MAX_CONCURRENT_STREAMS);
    loop {
        let (stream, peer) = tokio::select! {
            _ = &mut shutdown => break,
            accepted = listener.accept() => accepted,
        };
        let builder = builder.clone();
        let router = router
            .clone()
            .layer(axum::Extension(axum::extract::ConnectInfo(peer)))
            .layer(axum::Extension(axum::extract::ConnectInfo(PeerAddr(peer))));
        let mut close_rx = close_rx.clone();
        tokio::spawn(async move {
            let Some(prefixed) =
                read_protocol_preface(stream, header_read_timeout, &mut close_rx).await
            else {
                return;
            };
            let service = TowerToHyperService::new(router);
            let conn = builder.serve_connection_with_upgrades(TokioIo::new(prefixed), service);
            let mut conn = std::pin::pin!(conn);
            tokio::select! {
                _ = conn.as_mut() => {}
                _ = close_rx.changed() => {
                    conn.as_mut().graceful_shutdown();
                    let _ = conn.as_mut().await;
                }
            }
        });
    }
    drop(close_rx);
    let _ = close_tx.send(());
    close_tx.closed().await;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::{
        Router,
        extract::ws::WebSocketUpgrade,
        response::{
            IntoResponse,
            sse::{Event, Sse},
        },
        routing::{get, post},
    };
    use futures_util::{StreamExt, stream};
    use std::convert::Infallible;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio_tungstenite::connect_async;

    #[cfg(unix)]
    fn get_sockopt<T: Default>(fd: libc::c_int, level: libc::c_int, name: libc::c_int) -> T {
        let mut value = T::default();
        let mut len = size_of::<T>() as libc::socklen_t;
        // SAFETY: `fd` is an open socket descriptor and `value` matches `(level, name)`.
        let rc = unsafe {
            libc::getsockopt(
                fd,
                level,
                name,
                std::ptr::from_mut(&mut value).cast(),
                &mut len,
            )
        };
        assert_eq!(
            rc,
            0,
            "getsockopt({level}, {name}) failed: {}",
            io::Error::last_os_error()
        );
        value
    }

    #[tokio::test]
    async fn every_accepted_socket_disables_nagle() {
        tokio::time::timeout(Duration::from_secs(5), async {
            let tcp = TcpListener::bind("127.0.0.1:0").await.unwrap();
            let address = tcp.local_addr().unwrap();
            let mut listener = HttpListener::new(tcp);
            assert_eq!(listener.local_addr().unwrap(), address);
            for _ in 0..2 {
                let client = TcpStream::connect(address).await.unwrap();
                client.set_nodelay(false).unwrap();
                let (accepted, peer) = listener.accept().await;
                assert_eq!(peer, client.local_addr().unwrap());
                assert!(accepted.nodelay().unwrap());
                assert!(!client.nodelay().unwrap());
            }
        })
        .await
        .expect("loopback socket acceptance timed out");
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn accepted_socket_configures_keepalive_and_linux_user_timeout() {
        let tcp = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = tcp.local_addr().unwrap();
        let mut listener =
            HttpListener::with_limits(tcp, false, 4).with_write_timeout(Duration::from_secs(45));
        let _client = TcpStream::connect(address).await.unwrap();
        let (accepted, _) = listener.accept().await;
        let fd = accepted.raw_fd();
        let keepalive: libc::c_int = get_sockopt(fd, libc::SOL_SOCKET, libc::SO_KEEPALIVE);
        assert_ne!(keepalive, 0, "SO_KEEPALIVE must be enabled");
        #[cfg(target_os = "linux")]
        {
            let idle: libc::c_int = get_sockopt(fd, libc::IPPROTO_TCP, libc::TCP_KEEPIDLE);
            let interval: libc::c_int = get_sockopt(fd, libc::IPPROTO_TCP, libc::TCP_KEEPINTVL);
            let probes: libc::c_int = get_sockopt(fd, libc::IPPROTO_TCP, libc::TCP_KEEPCNT);
            let user_timeout: libc::c_uint =
                get_sockopt(fd, libc::IPPROTO_TCP, libc::TCP_USER_TIMEOUT);
            assert_eq!(idle, TCP_KEEPALIVE_IDLE_SECS);
            assert_eq!(interval, TCP_KEEPALIVE_INTERVAL_SECS);
            assert_eq!(probes, TCP_KEEPALIVE_PROBES);
            assert_eq!(user_timeout, 45_000);
        }
    }

    #[tokio::test]
    async fn connection_limit_blocks_excess_accept_until_release() {
        let tcp = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = tcp.local_addr().unwrap();
        let mut listener = HttpListener::with_limits(tcp, false, 1);
        let _c1 = TcpStream::connect(address).await.unwrap();
        let (accepted1, _) = listener.accept().await;
        let _c2 = TcpStream::connect(address).await.unwrap();
        assert!(
            tokio::time::timeout(Duration::from_millis(50), listener.accept())
                .await
                .is_err(),
            "second accept must wait while the single connection permit is held"
        );
        drop(accepted1);
        let (_accepted2, _) = tokio::time::timeout(Duration::from_secs(2), listener.accept())
            .await
            .expect("second accept should proceed once the first stream drops");
    }

    #[tokio::test]
    async fn stalled_write_times_out_and_releases_connection_permit() {
        let tcp = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = tcp.local_addr().unwrap();
        let mut listener =
            HttpListener::with_limits(tcp, false, 1).with_write_timeout(Duration::from_millis(80));
        let _unread_client = TcpStream::connect(address).await.unwrap();
        let (mut accepted, _) = listener.accept().await;

        let chunk = vec![b'x'; 64 * 1024];
        let err = tokio::time::timeout(Duration::from_secs(5), async {
            loop {
                if let Err(err) = accepted.write_all(&chunk).await {
                    return err;
                }
            }
        })
        .await
        .expect("stalled socket write should hit write_timeout instead of hanging");
        assert_eq!(err.kind(), io::ErrorKind::TimedOut);
        assert_eq!(
            accepted.shutdown().await.unwrap_err().kind(),
            io::ErrorKind::TimedOut,
            "subsequent shutdown on an already timed-out stream should fail immediately"
        );
        drop(accepted);

        let _client2 = TcpStream::connect(address).await.unwrap();
        let (_accepted2, _) = tokio::time::timeout(Duration::from_secs(2), listener.accept())
            .await
            .expect("connection permit should be released after timed-out stream drops");
    }

    #[tokio::test]
    async fn slow_draining_peer_resets_write_timeout_on_progress() {
        let tcp = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = tcp.local_addr().unwrap();
        let mut listener = HttpListener::with_limits(tcp, false, 2)
            .with_write_timeout(Duration::from_millis(180));
        let mut client = TcpStream::connect(address).await.unwrap();
        let (mut accepted, _) = listener.accept().await;

        let total_bytes = 8 * 1024 * 1024usize;
        let writer = tokio::spawn(async move {
            let chunk = vec![b'a'; 64 * 1024];
            let mut remaining = total_bytes;
            while remaining > 0 {
                let n = remaining.min(chunk.len());
                accepted.write_all(&chunk[..n]).await?;
                remaining -= n;
            }
            accepted.shutdown().await
        });

        let mut read = 0usize;
        let mut buf = vec![0u8; 64 * 1024];
        let mut pauses = 0usize;
        while read < total_bytes {
            let n = client.read(&mut buf).await.unwrap();
            assert!(n > 0);
            read += n;
            if pauses < 6 && read >= (pauses + 1) * (total_bytes / 7) {
                pauses += 1;
                tokio::time::sleep(Duration::from_millis(50)).await;
            }
        }
        writer
            .await
            .unwrap()
            .expect("slow reader making periodic progress must not time out");
    }

    #[tokio::test]
    async fn stalled_sse_client_releases_ingress_slot_after_write_timeout() {
        let ingress_slots = Arc::new(Semaphore::new(1));
        let slots = ingress_slots.clone();
        let app = Router::new().route(
            "/stream",
            post(move || {
                let slots = slots.clone();
                async move {
                    let Ok(permit) = slots.try_acquire_owned() else {
                        return (axum::http::StatusCode::TOO_MANY_REQUESTS, "full").into_response();
                    };
                    let payload = "x".repeat(16 * 1024);
                    let stream = async_stream::stream! {
                        let _ingress = permit;
                        for _ in 0..4096 {
                            yield Ok::<_, Infallible>(Event::default().data(payload.clone()));
                        }
                    };
                    Sse::new(stream).into_response()
                }
            }),
        );

        let tcp = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = tcp.local_addr().unwrap();
        let listener =
            HttpListener::with_limits(tcp, false, 4).with_write_timeout(Duration::from_millis(120));
        let (stop_tx, stop_rx) = tokio::sync::oneshot::channel::<()>();
        let server = tokio::spawn(serve_http(listener, app, async {
            let _ = stop_rx.await;
        }));

        let mut stalled = TcpStream::connect(address).await.unwrap();
        stalled
            .write_all(b"POST /stream HTTP/1.1\r\nHost: localhost\r\nContent-Length: 0\r\n\r\n")
            .await
            .unwrap();
        // Keep `stalled` open without reading a single response byte.
        tokio::time::timeout(Duration::from_secs(2), async {
            while ingress_slots.available_permits() == 1 {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .expect("stalled stream should acquire the single ingress permit");

        // While the unread peer remains connected, the write timeout must abort the
        // stalled response and return the ingress permit.
        tokio::time::timeout(Duration::from_secs(5), async {
            while ingress_slots.available_permits() == 0 {
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
        })
        .await
        .expect("stalled SSE client should release ingress permit after write timeout");
        assert_eq!(ingress_slots.available_permits(), 1);

        // Verify a new healthy client is immediately admitted instead of receiving 429.
        let mut healthy = TcpStream::connect(address).await.unwrap();
        healthy
            .write_all(b"POST /stream HTTP/1.1\r\nHost: localhost\r\nContent-Length: 0\r\n\r\n")
            .await
            .unwrap();
        let mut header = vec![0u8; 64];
        let n = tokio::time::timeout(Duration::from_secs(2), healthy.read(&mut header))
            .await
            .unwrap()
            .unwrap();
        assert!(
            std::str::from_utf8(&header[..n])
                .unwrap()
                .starts_with("HTTP/1.1 200 OK"),
            "expected 200 OK after stalled slot reclamation, got {:?}",
            String::from_utf8_lossy(&header[..n])
        );

        drop(healthy);
        drop(stalled);
        let _ = stop_tx.send(());
        let _ = tokio::time::timeout(Duration::from_secs(2), server).await;
    }

    fn test_router() -> Router {
        Router::new()
            .route("/health", get(|| async { "ok" }))
            .route(
                "/sse",
                get(|| async {
                    let s = stream::once(async {
                        Ok::<_, Infallible>(Event::default().data("first"))
                    })
                    .chain(stream::pending());
                    Sse::new(s)
                }),
            )
            .route(
                "/ws",
                get(|ws: WebSocketUpgrade| async move {
                    ws.on_upgrade(|mut socket| async move {
                        let _ = socket.recv().await;
                    })
                    .into_response()
                }),
            )
    }

    async fn assert_health_ok(address: SocketAddr) {
        let mut healthy = TcpStream::connect(address).await.unwrap();
        healthy
            .write_all(b"GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n")
            .await
            .unwrap();
        let mut resp = Vec::new();
        tokio::time::timeout(Duration::from_secs(2), healthy.read_to_end(&mut resp))
            .await
            .expect("healthy client must be admitted once prior connection permit is released")
            .unwrap();
        let text = String::from_utf8_lossy(&resp);
        assert!(text.contains("200 OK") && text.contains("ok"), "{text}");
    }

    #[tokio::test]
    async fn slowloris_and_leading_blank_lines_time_out_and_free_permit() {
        let tcp = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = tcp.local_addr().unwrap();
        let listener = HttpListener::with_timeout(tcp, false, 1, Duration::from_millis(180));
        let (shutdown_tx, shutdown_rx) = tokio::sync::oneshot::channel();
        let server = tokio::spawn(serve_http(listener, test_router(), async {
            let _ = shutdown_rx.await;
        }));

        // Partial headers dripped slower than the deadline must close and release permit.
        let mut client1 = TcpStream::connect(address).await.unwrap();
        let mut buf = [0u8; 64];
        let closed = tokio::time::timeout(Duration::from_secs(2), async {
            for byte in b"GET /health HTTP/1.1\r\nHost: x\r\n" {
                if client1.write_all(&[*byte]).await.is_err() {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(50)).await;
            }
            loop {
                match client1.read(&mut buf).await {
                    Ok(0) | Err(_) => break,
                    Ok(_) => continue,
                }
            }
        })
        .await;
        assert!(
            closed.is_ok(),
            "stalled header client must be closed by header_read_timeout"
        );
        drop(client1);

        // Leading blank lines (\n\n) must be admitted (proving permit release) and still time out.
        let mut client2 = TcpStream::connect(address).await.unwrap();
        client2.write_all(b"\n\n").await.unwrap();
        let n = tokio::time::timeout(Duration::from_secs(2), client2.read(&mut buf))
            .await
            .expect("leading blank lines must still time out")
            .unwrap();
        assert_eq!(n, 0, "server should close connection on header timeout");
        drop(client2);

        // A healthy client proves the single connection permit was released after client2 timed out.
        assert_health_ok(address).await;

        let _ = shutdown_tx.send(());
        server.await.unwrap().unwrap();
    }

    #[tokio::test]
    async fn pipelined_get_and_head_idle_socket_still_times_out() {
        let tcp = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = tcp.local_addr().unwrap();
        let listener = HttpListener::with_timeout(tcp, false, 1, Duration::from_millis(180));
        let (shutdown_tx, shutdown_rx) = tokio::sync::oneshot::channel();
        let server = tokio::spawn(serve_http(listener, test_router(), async {
            let _ = shutdown_rx.await;
        }));

        let mut client = TcpStream::connect(address).await.unwrap();
        client
            .write_all(
                b"GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n\
                  HEAD /health HTTP/1.1\r\nHost: localhost\r\n\r\n",
            )
            .await
            .unwrap();
        let mut buf = vec![0u8; 1024];
        let mut total = 0usize;
        let deadline = tokio::time::Instant::now() + Duration::from_secs(2);
        loop {
            let n = tokio::time::timeout_at(deadline, client.read(&mut buf[total..]))
                .await
                .expect("idle pipelined connection must close after header_read_timeout")
                .unwrap();
            if n == 0 {
                break;
            }
            total += n;
        }
        let response = String::from_utf8_lossy(&buf[..total]);
        assert!(response.contains("200 OK"), "{response}");
        assert!(response.contains("ok"), "{response}");
        drop(client);

        // A healthy client proves the single connection permit was released.
        assert_health_ok(address).await;

        let _ = shutdown_tx.send(());
        server.await.unwrap().unwrap();
    }

    #[tokio::test]
    async fn active_sse_and_websocket_survive_header_read_timeout() {
        let tcp = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = tcp.local_addr().unwrap();
        let listener = HttpListener::with_timeout(tcp, false, 4, Duration::from_millis(120));
        let (shutdown_tx, shutdown_rx) = tokio::sync::oneshot::channel();
        let server = tokio::spawn(serve_http(listener, test_router(), async {
            let _ = shutdown_rx.await;
        }));

        // Active SSE stream stays open well past header_read_timeout.
        let mut sse = TcpStream::connect(address).await.unwrap();
        sse.write_all(b"GET /sse HTTP/1.1\r\nHost: localhost\r\n\r\n")
            .await
            .unwrap();
        let mut buf = [0u8; 256];
        let n = tokio::time::timeout(Duration::from_secs(2), sse.read(&mut buf))
            .await
            .unwrap()
            .unwrap();
        assert!(String::from_utf8_lossy(&buf[..n]).contains("200 OK"));
        assert!(
            tokio::time::timeout(Duration::from_millis(280), sse.read(&mut buf))
                .await
                .is_err(),
            "active SSE stream must not be closed by header_read_timeout"
        );
        drop(sse);

        // Upgraded WebSocket connection stays open well past header_read_timeout.
        let (mut ws, resp) = connect_async(format!("ws://{address}/ws")).await.unwrap();
        assert_eq!(resp.status(), axum::http::StatusCode::SWITCHING_PROTOCOLS);
        tokio::time::sleep(Duration::from_millis(280)).await;
        assert!(
            tokio::time::timeout(Duration::from_millis(50), ws.next())
                .await
                .is_err(),
            "upgraded WebSocket must not be closed by header_read_timeout"
        );
        drop(ws);

        let _ = shutdown_tx.send(());
        server.await.unwrap().unwrap();
    }

    #[tokio::test]
    async fn zero_byte_and_partial_h2_preface_stalls_time_out_and_free_permit() {
        let tcp = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = tcp.local_addr().unwrap();
        let listener = HttpListener::with_timeout(tcp, false, 1, Duration::from_millis(120));
        let (shutdown_tx, shutdown_rx) = tokio::sync::oneshot::channel();
        let server = tokio::spawn(serve_http(listener, test_router(), async {
            let _ = shutdown_rx.await;
        }));

        // 0-byte stalled connection must time out during protocol detection.
        let mut zero_byte = TcpStream::connect(address).await.unwrap();
        let mut buf = [0u8; 64];
        let n = tokio::time::timeout(Duration::from_secs(2), zero_byte.read(&mut buf))
            .await
            .expect("0-byte stalled connection must be closed on protocol-detection timeout")
            .unwrap();
        assert_eq!(n, 0);
        drop(zero_byte);

        // Partial HTTP/2 preface stall ("PRI * HTTP/2") must also time out and release the permit.
        let mut partial_h2 = TcpStream::connect(address).await.unwrap();
        partial_h2.write_all(b"PRI * HTTP/2").await.unwrap();
        let n = tokio::time::timeout(Duration::from_secs(2), partial_h2.read(&mut buf))
            .await
            .expect("partial HTTP/2 preface stall must be closed on timeout")
            .unwrap();
        assert_eq!(n, 0);
        drop(partial_h2);

        // Healthy HTTP/1.1 client proves the single connection permit was reclaimed.
        assert_health_ok(address).await;

        let _ = shutdown_tx.send(());
        server.await.unwrap().unwrap();
    }

    #[tokio::test]
    async fn unresponsive_http2_peer_is_closed_by_keep_alive_and_frees_permit() {
        let tcp = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = tcp.local_addr().unwrap();
        let listener = HttpListener::with_timeout(tcp, false, 1, Duration::from_millis(500))
            .with_http2_keep_alive(Duration::from_millis(60), Duration::from_millis(80));
        let (shutdown_tx, shutdown_rx) = tokio::sync::oneshot::channel();
        let server = tokio::spawn(serve_http(listener, test_router(), async {
            let _ = shutdown_rx.await;
        }));

        // Complete the HTTP/2 prior-knowledge preface and empty client SETTINGS frame,
        // verify the server speaks HTTP/2 (sends SETTINGS frame type 0x04), then ignore
        // server PING frames until the keep-alive timeout closes the connection.
        let mut h2 = TcpStream::connect(address).await.unwrap();
        h2.write_all(H2_PREFACE).await.unwrap();
        h2.write_all(&[0, 0, 0, 0x04, 0, 0, 0, 0, 0]).await.unwrap();
        let mut frame_hdr = [0u8; 9];
        tokio::time::timeout(Duration::from_secs(2), h2.read_exact(&mut frame_hdr))
            .await
            .expect("server must respond with HTTP/2 SETTINGS frame")
            .unwrap();
        assert_eq!(frame_hdr[3], 0x04, "expected HTTP/2 SETTINGS frame (type 4)");

        // Drain server frames without sending PING ACK until EOF.
        let mut sink = [0u8; 256];
        let closed = tokio::time::timeout(Duration::from_secs(2), async {
            loop {
                match h2.read(&mut sink).await {
                    Ok(0) | Err(_) => break,
                    Ok(_) => continue,
                }
            }
        })
        .await;
        assert!(
            closed.is_ok(),
            "unresponsive HTTP/2 peer must be closed by keep-alive timeout"
        );
        drop(h2);

        // Healthy HTTP/1.1 client proves the single connection permit was reclaimed.
        assert_health_ok(address).await;

        let _ = shutdown_tx.send(());
        server.await.unwrap().unwrap();
    }

    #[tokio::test]
    async fn serve_http_preserves_connect_info_peer_addr() {
        use axum::{extract::ConnectInfo, routing::get};

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let app = Router::new().route(
            "/peer",
            get(|ConnectInfo(addr): ConnectInfo<SocketAddr>| async move { addr.ip().to_string() }),
        );
        let (stop_tx, stop_rx) = tokio::sync::oneshot::channel::<()>();
        let server = tokio::spawn(serve_http(HttpListener::new(listener), app, async move {
            let _ = stop_rx.await;
        }));
        let mut client = TcpStream::connect(address).await.unwrap();
        client
            .write_all(b"GET /peer HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n")
            .await
            .unwrap();
        let mut buf = Vec::new();
        tokio::time::timeout(Duration::from_secs(2), client.read_to_end(&mut buf))
            .await
            .unwrap()
            .unwrap();
        let text = String::from_utf8_lossy(&buf);
        assert!(text.starts_with("HTTP/1.1 200 OK"), "unexpected response: {text:?}");
        assert!(text.ends_with("127.0.0.1"), "expected loopback ConnectInfo, got: {text:?}");
        let _ = stop_tx.send(());
        let _ = tokio::time::timeout(Duration::from_secs(2), server).await;
    }
}
