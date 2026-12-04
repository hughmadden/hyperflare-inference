/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Direct-I/O storage backend for `AsyncTransfer`: Linux `io_uring` with registered files,
//! and a cross-platform `pread` fallback for non-Linux hosts and unit tests.

use std::{
    fs::File,
    io,
    time::{Duration, Instant},
};

use super::scheduler::OpId;

/// Result of one completed asynchronous read operation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IoCompletion {
    pub op_id: OpId,
    pub ok: bool,
}

/// Non-blocking direct-I/O reader driving storage transfers into pinned host memory.
pub trait IoBackend: Send {
    /// Enqueue one aligned read of `nbytes` bytes from `file_index` at `file_offset` into `dst`.
    ///
    /// # Safety
    /// `dst` must point to at least `nbytes` writable, aligned bytes that remain live and
    /// unaliased until a matching [`IoCompletion`] is harvested or [`Self::cancel_and_drain`]
    /// returns `true`.
    unsafe fn submit_read(
        &mut self,
        op_id: OpId,
        file_index: u32,
        file_offset: u64,
        dst: *mut u8,
        nbytes: u64,
    ) -> io::Result<()>;

    /// Flush any locally staged submission entries to the kernel without blocking.
    fn flush(&mut self) -> io::Result<()>;

    /// Number of staged submission entries not yet accepted by the kernel.
    fn pending_submissions(&self) -> usize {
        0
    }

    /// Harvest all currently completed I/O operations without blocking.
    fn poll_completions(&mut self, out: &mut Vec<IoCompletion>) -> io::Result<()>;

    /// Number of submitted reads whose completion has not yet been harvested.
    fn in_flight(&self) -> usize;

    /// Cancel and drain all in-flight reads within `timeout`, appending every harvested
    /// completion to `out`. Returns `true` iff `in_flight() == 0`.
    fn cancel_and_drain(&mut self, timeout: Duration, out: &mut Vec<IoCompletion>) -> bool;
}

#[cfg(target_os = "linux")]
pub mod linux_uring {
    use super::*;
    use io_uring::{IoUring, opcode, types};
    use std::{collections::HashMap, os::fd::AsRawFd};

    const RING_ENTRIES: u32 = 128;

    /// Linux `io_uring` direct-I/O reader with registered fixed file descriptors.
    pub struct IoUringBackend {
        ring: IoUring,
        _files: Vec<File>,
        registered_files: bool,
        raw_fds: Vec<i32>,
        expected: HashMap<OpId, u64>,
        queued_sqes: usize,
    }

    // SAFETY: One worker thread exclusively owns `IoUringBackend`, its file handles, and its ring.
    unsafe impl Send for IoUringBackend {}

    impl IoUringBackend {
        /// Construct a new `io_uring` backend from direct-I/O opened files.
        pub fn new(files: Vec<File>) -> io::Result<Self> {
            let ring = IoUring::new(RING_ENTRIES)?;
            let raw_fds: Vec<i32> = files.iter().map(AsRawFd::as_raw_fd).collect();
            let registered_files = if raw_fds.is_empty() {
                false
            } else {
                ring.submitter().register_files(&raw_fds).is_ok()
            };
            Ok(Self {
                ring,
                _files: files,
                registered_files,
                raw_fds,
                expected: HashMap::new(),
                queued_sqes: 0,
            })
        }

        fn push_read_sqe(
            &mut self,
            op_id: OpId,
            file_index: u32,
            file_offset: u64,
            dst: *mut u8,
            nbytes: u32,
        ) -> io::Result<()> {
            let entry = if self.registered_files {
                opcode::Read::new(types::Fixed(file_index), dst, nbytes)
                    .offset(file_offset)
                    .build()
                    .user_data(op_id)
            } else {
                let fd = *self
                    .raw_fds
                    .get(file_index as usize)
                    .ok_or(io::ErrorKind::InvalidInput)?;
                opcode::Read::new(types::Fd(fd), dst, nbytes)
                    .offset(file_offset)
                    .build()
                    .user_data(op_id)
            };
            // Flush once if the submission queue is momentarily full.
            if self.ring.submission().is_full() {
                self.flush()?;
            }
            // SAFETY: Caller guarantees `dst..dst+nbytes` stays live until completion or drain.
            unsafe {
                self.ring
                    .submission()
                    .push(&entry)
                    .map_err(|_| io::Error::new(io::ErrorKind::WouldBlock, "io_uring SQ full"))?;
            }
            self.queued_sqes += 1;
            Ok(())
        }

        #[cfg(test)]
        pub(super) fn insert_synthetic_inflight_for_test(&mut self, op_id: OpId, nbytes: u64) {
            self.expected.insert(op_id, nbytes);
        }
    }

    const MAX_EINTR_RETRIES: usize = 16;

    pub(super) fn flush_queued_sqes(
        queued_sqes: &mut usize,
        mut submit: impl FnMut() -> io::Result<usize>,
    ) -> io::Result<()> {
        let mut eintr_retries = 0usize;
        while *queued_sqes > 0 {
            match submit() {
                Ok(0) => break,
                Ok(submitted) => {
                    *queued_sqes = queued_sqes.saturating_sub(submitted);
                    eintr_retries = 0;
                }
                Err(err) if err.raw_os_error() == Some(libc::EINTR) => {
                    eintr_retries += 1;
                    if eintr_retries >= MAX_EINTR_RETRIES {
                        return Err(err);
                    }
                }
                Err(err) => return Err(err),
            }
        }
        Ok(())
    }

    impl IoBackend for IoUringBackend {
        unsafe fn submit_read(
            &mut self,
            op_id: OpId,
            file_index: u32,
            file_offset: u64,
            dst: *mut u8,
            nbytes: u64,
        ) -> io::Result<()> {
            if (file_index as usize) >= self.raw_fds.len() {
                return Err(io::ErrorKind::InvalidInput.into());
            }
            let len_u32 = u32::try_from(nbytes).map_err(|_| io::ErrorKind::InvalidInput)?;
            self.push_read_sqe(op_id, file_index, file_offset, dst, len_u32)?;
            self.expected.insert(op_id, nbytes);
            Ok(())
        }

        fn flush(&mut self) -> io::Result<()> {
            let ring = &mut self.ring;
            flush_queued_sqes(&mut self.queued_sqes, || ring.submit())
        }

        fn pending_submissions(&self) -> usize {
            self.queued_sqes
        }

        fn poll_completions(&mut self, out: &mut Vec<IoCompletion>) -> io::Result<()> {
            let mut cq = self.ring.completion();
            for cqe in &mut cq {
                let op_id = cqe.user_data();
                if op_id == 0 {
                    // Internal cancel SQE completion.
                    continue;
                }
                let expected = self.expected.remove(&op_id);
                let result = cqe.result();
                let ok = expected.is_some_and(|want| result >= 0 && (result as u64) == want);
                out.push(IoCompletion { op_id, ok });
            }
            Ok(())
        }

        fn in_flight(&self) -> usize {
            self.expected.len()
        }

        fn cancel_and_drain(&mut self, timeout: Duration, out: &mut Vec<IoCompletion>) -> bool {
            let _ = self.flush();
            if !self.expected.is_empty() {
                // Request asynchronous cancellation for every pending op.
                let pending_ids: Vec<OpId> = self.expected.keys().copied().collect();
                for op_id in pending_ids {
                    let cancel = opcode::AsyncCancel::new(op_id).build().user_data(0);
                    if self.ring.submission().is_full() {
                        if let Ok(submitted) = self.ring.submit() {
                            self.queued_sqes = self.queued_sqes.saturating_sub(submitted);
                        }
                    }
                    // SAFETY: AsyncCancel references no caller buffer.
                    let _ = unsafe { self.ring.submission().push(&cancel) };
                }
                if let Ok(submitted) = self.ring.submit() {
                    self.queued_sqes = self.queued_sqes.saturating_sub(submitted);
                }
            }
            let deadline = Instant::now() + timeout;
            while !self.expected.is_empty() {
                let _ = self.poll_completions(out);
                if self.expected.is_empty() {
                    break;
                }
                let Some(remaining) = deadline.checked_duration_since(Instant::now()) else {
                    return false;
                };
                if remaining.is_zero() {
                    return false;
                }
                let ts = types::Timespec::from(remaining);
                let args = types::SubmitArgs::new().timespec(&ts);
                match self.ring.submitter().submit_with_args(1, &args) {
                    Ok(submitted) => {
                        self.queued_sqes = self.queued_sqes.saturating_sub(submitted);
                    }
                    Err(err) if err.raw_os_error() == Some(libc::ETIME) => {
                        let _ = self.poll_completions(out);
                        return self.expected.is_empty();
                    }
                    Err(err) if err.raw_os_error() == Some(libc::EINTR) => continue,
                    Err(_) => {
                        if let Ok(submitted) = self.ring.submit() {
                            self.queued_sqes = self.queued_sqes.saturating_sub(submitted);
                        }
                        let _ = self.poll_completions(out);
                        if self.expected.is_empty() {
                            break;
                        }
                        let Some(left) = deadline.checked_duration_since(Instant::now()) else {
                            return false;
                        };
                        std::thread::sleep(Duration::from_millis(1).min(left));
                    }
                }
            }
            true
        }
    }
}

/// Synchronous `pread`-backed fallback for non-Linux targets and non-`O_DIRECT` unit tests.
pub struct PreadBackend {
    files: Vec<File>,
    completed: Vec<IoCompletion>,
}

impl PreadBackend {
    pub fn new(files: Vec<File>) -> Self {
        Self {
            files,
            completed: Vec::new(),
        }
    }
}

impl IoBackend for PreadBackend {
    unsafe fn submit_read(
        &mut self,
        op_id: OpId,
        file_index: u32,
        file_offset: u64,
        dst: *mut u8,
        nbytes: u64,
    ) -> io::Result<()> {
        let file = self
            .files
            .get(file_index as usize)
            .ok_or(io::ErrorKind::InvalidInput)?;
        let len = usize::try_from(nbytes).map_err(|_| io::ErrorKind::InvalidInput)?;
        let mut done = 0usize;
        let mut ok = true;
        while done < len {
            // SAFETY: Caller guarantees `dst..dst+len` is writable for the read duration.
            match unsafe { crate::os::read_at_raw(file, dst.add(done), len - done, file_offset + done as u64) } {
                Ok(0) => {
                    ok = false;
                    break;
                }
                Ok(n) => done += n,
                Err(_) => {
                    ok = false;
                    break;
                }
            }
        }
        self.completed.push(IoCompletion { op_id, ok });
        Ok(())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }

    fn poll_completions(&mut self, out: &mut Vec<IoCompletion>) -> io::Result<()> {
        out.append(&mut self.completed);
        Ok(())
    }

    fn in_flight(&self) -> usize {
        self.completed.len()
    }

    fn cancel_and_drain(&mut self, _timeout: Duration, out: &mut Vec<IoCompletion>) -> bool {
        out.append(&mut self.completed);
        true
    }
}

/// Construct the platform [`IoBackend`] from already-opened direct-I/O file handles.
pub fn from_direct_files(files: Vec<File>) -> io::Result<Box<dyn IoBackend>> {
    #[cfg(target_os = "linux")]
    {
        Ok(Box::new(linux_uring::IoUringBackend::new(files)?))
    }
    #[cfg(not(target_os = "linux"))]
    {
        Ok(Box::new(PreadBackend::new(files)))
    }
}

#[cfg(all(test, target_os = "linux"))]
mod tests {
    use super::{IoBackend, IoCompletion, linux_uring::IoUringBackend};
    use std::{
        fs::File,
        os::fd::FromRawFd,
        time::{Duration, Instant},
    };

    #[test]
    fn uring_cancel_and_drain_bounds_wait_with_timespec() {
        let mut pipe_fds = [0i32; 2];
        assert_eq!(unsafe { libc::pipe(pipe_fds.as_mut_ptr()) }, 0);
        let read_end = unsafe { File::from_raw_fd(pipe_fds[0]) };
        let write_end = unsafe { File::from_raw_fd(pipe_fds[1]) };

        let mut pipe_backend = IoUringBackend::new(vec![read_end]).expect("create pipe io_uring");
        let mut buf = [0u8; 64];
        unsafe {
            pipe_backend
                .submit_read(7, 0, 0, buf.as_mut_ptr(), 64)
                .expect("submit pipe read");
        }
        assert_eq!(pipe_backend.pending_submissions(), 1);
        pipe_backend.flush().expect("flush pipe read");
        assert_eq!(pipe_backend.pending_submissions(), 0);
        let mut out: Vec<IoCompletion> = Vec::new();
        let start = Instant::now();
        // Cancelable pipe read must drain promptly and return true.
        assert!(pipe_backend.cancel_and_drain(Duration::from_secs(1), &mut out));
        assert!(start.elapsed() < Duration::from_secs(1));
        assert_eq!(pipe_backend.in_flight(), 0);
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].op_id, 7);
        assert!(!out[0].ok);
        drop(write_end);

        // Verify timeout expiry via submit_with_args + Timespec when an expected op never
        // completes (AsyncCancel emits -ENOENT with user_data 0, then wait hits ETIME).
        let mut uncompletable_fds = [0i32; 2];
        assert_eq!(unsafe { libc::pipe(uncompletable_fds.as_mut_ptr()) }, 0);
        let r2 = unsafe { File::from_raw_fd(uncompletable_fds[0]) };
        let w2 = unsafe { File::from_raw_fd(uncompletable_fds[1]) };
        let mut stuck = IoUringBackend::new(vec![r2]).expect("create second io_uring");
        stuck.insert_synthetic_inflight_for_test(99, 64);
        out.clear();
        let timeout = Duration::from_millis(50);
        let t0 = Instant::now();
        let drained = stuck.cancel_and_drain(timeout, &mut out);
        let elapsed = t0.elapsed();
        assert!(!drained, "uncompleted op must return false on drain timeout");
        assert!(
            elapsed >= Duration::from_millis(35) && elapsed < Duration::from_secs(1),
            "cancel_and_drain elapsed {:?} outside bounded timeout window",
            elapsed
        );
        assert_eq!(stuck.in_flight(), 1);
        drop(w2);
    }

    #[test]
    fn flush_queued_sqes_retries_eintr_handles_partial_submit_and_preserves_unsubmitted_count() {
        use super::linux_uring::flush_queued_sqes;
        use std::collections::VecDeque;

        // EINTR retries and partial submissions drain all queued SQEs cleanly.
        let mut queued = 3usize;
        let mut responses = VecDeque::from([
            Err(std::io::Error::from_raw_os_error(libc::EINTR)),
            Ok(1),
            Err(std::io::Error::from_raw_os_error(libc::EINTR)),
            Ok(2),
        ]);
        flush_queued_sqes(&mut queued, || responses.pop_front().unwrap()).expect("flush succeeds");
        assert_eq!(queued, 0);
        assert!(responses.is_empty());

        // Returning Ok(0) stops the inner loop without spinning while retaining queued > 0
        // so the worker retries flushing on the next iteration.
        let mut queued = 2usize;
        let mut calls = 0usize;
        flush_queued_sqes(&mut queued, || {
            calls += 1;
            Ok(0)
        })
        .expect("Ok(0) returns cleanly");
        assert_eq!(calls, 1);
        assert_eq!(queued, 2);

        // Non-EINTR errors propagate immediately while keeping unsubmitted SQEs accounted for.
        let mut queued = 2usize;
        let mut responses = VecDeque::from([
            Ok(1),
            Err(std::io::Error::from_raw_os_error(libc::EBUSY)),
        ]);
        let err = flush_queued_sqes(&mut queued, || responses.pop_front().unwrap())
            .expect_err("EBUSY propagates");
        assert_eq!(err.raw_os_error(), Some(libc::EBUSY));
        assert_eq!(queued, 1);

        // Consecutive EINTR retries are bounded so the worker loop still polls shutdown state.
        let mut queued = 2usize;
        let mut eintr_calls = 0usize;
        let err = flush_queued_sqes(&mut queued, || {
            eintr_calls += 1;
            Err(std::io::Error::from_raw_os_error(libc::EINTR))
        })
        .expect_err("bounded EINTR retry returns EINTR");
        assert_eq!(err.raw_os_error(), Some(libc::EINTR));
        assert_eq!(eintr_calls, 16);
        assert_eq!(queued, 2);
    }
}
