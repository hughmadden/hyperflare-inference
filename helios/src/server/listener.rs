/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

use axum::serve::Listener;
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
    io::{AsyncRead, AsyncWrite, ReadBuf},
    net::{TcpListener, TcpStream},
    sync::{OwnedSemaphorePermit, Semaphore},
    time::Sleep,
};

#[cfg(test)]
const DEFAULT_MAX_CONNECTIONS: usize = 256;
pub(super) const DEFAULT_WRITE_TIMEOUT: Duration = Duration::from_secs(60);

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
        Self {
            listener,
            log_to_stderr,
            connections: Arc::new(Semaphore::new(max_connections.max(1))),
            write_timeout: DEFAULT_WRITE_TIMEOUT,
        }
    }

    #[cfg(test)]
    pub(super) fn with_write_timeout(mut self, write_timeout: Duration) -> Self {
        self.write_timeout = write_timeout;
        self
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

#[cfg(test)]
mod tests {
    use super::*;
    use axum::{
        Router,
        response::{
            IntoResponse,
            sse::{Event, Sse},
        },
        routing::post,
    };
    use std::convert::Infallible;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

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
        let server = tokio::spawn(async move {
            axum::serve(listener, app)
                .with_graceful_shutdown(async {
                    let _ = stop_rx.await;
                })
                .await
        });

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
}
