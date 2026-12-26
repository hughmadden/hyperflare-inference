/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

use crate::Result;
use crate::cuda::Stream;
use std::ffi::c_void;

#[cfg(any(feature = "runtime-core", test))]
pub(crate) const MODULE_NAME: &str = "queued_upload";
#[cfg(any(feature = "runtime-core", test))]
pub(crate) const LEGACY_SM89_MODULE_NAME: &str = "queued_upload_sm89";

#[cfg(any(feature = "runtime-core", test))]
pub(crate) fn is_module_name(name: &str) -> bool {
    matches!(name, MODULE_NAME | LEGACY_SM89_MODULE_NAME)
}

pub(crate) struct QueuedCopy {
    function: usize,
    wait_generation: usize,
}

impl QueuedCopy {
    #[cfg(any(windows, all(test, feature = "runtime-core")))]
    pub(crate) fn resolve(function: impl Fn(&std::ffi::CStr) -> Result<usize>) -> Result<Self> {
        Ok(Self {
            function: function(c"copy_mapped_bytes")?,
            wait_generation: function(c"wait_embedding_generation")?,
        })
    }

    /// The mapped flag and the host reader that releases this generation outlive the stream.
    pub(crate) unsafe fn wait_for_rows(
        &self,
        stream: &Stream,
        mut flag: usize,
        mut generation: u32,
    ) -> Result<()> {
        let mut args: [*mut c_void; 2] = [(&raw mut flag).cast(), (&raw mut generation).cast()];
        unsafe {
            stream.launch_1d(
                self.wait_generation,
                1,
                1,
                0,
                &mut args,
                "wait for queued embedding rows",
            )
        }
    }

    /// Both address ranges belong to the stream's context and outlive the submission.
    /// The staging owner publishes the source bytes before this kernel can run.
    pub(crate) unsafe fn copy(
        &self,
        stream: &Stream,
        mut dst: usize,
        mut src: usize,
        mut len: usize,
    ) -> Result<()> {
        if len == 0 {
            return Ok(());
        }
        let grid = len.div_ceil(128).min(1024) as u32;
        let mut args: [*mut c_void; 3] = [
            (&raw mut dst).cast(),
            (&raw mut src).cast(),
            (&raw mut len).cast(),
        ];
        unsafe {
            stream.launch_1d(
                self.function,
                grid,
                128,
                0,
                &mut args,
                "copy queued host bytes",
            )
        }
    }
}

#[cfg(all(test, feature = "runtime-core"))]
mod tests {
    use super::*;
    use crate::runtime_core::driver::Driver;
    use std::sync::atomic::{AtomicU32, Ordering};
    use std::time::Duration;

    #[test]
    fn queued_upload_module_names_include_current_and_legacy_sm89() {
        assert!(is_module_name(MODULE_NAME));
        assert!(is_module_name(LEGACY_SM89_MODULE_NAME));
        assert!(!is_module_name("kv_codec_gpu"));
    }

    #[test]
    #[ignore = "requires an SM80, SM86, or SM89 GPU on CUDA device 0"]
    fn queued_rows_wait_for_exact_generation_and_copy_published_bytes() {
        const BYTES: usize = 8193;
        let driver = Driver::load().unwrap();
        let mut ctx = std::ptr::null_mut();
        let mut device = 0;
        let mut dst = 0;
        // SAFETY: All driver outputs are live and have the declared type.
        unsafe {
            driver.check("cuInit", (driver.init)(0)).unwrap();
            driver
                .check("cuDeviceGet", (driver.device)(&mut device, 0))
                .unwrap();
            driver
                .check(
                    "cuCtxCreate_v2",
                    (driver.context_create)(&mut ctx, 0, device),
                )
                .unwrap();
            driver
                .check("cuMemAlloc_v2", (driver.allocate)(&mut dst, BYTES))
                .unwrap();
        }
        {
            let stream = Stream::open(ctx as usize, device).unwrap();
            let image = std::fs::read(std::env::var_os("FLARE_TEST_QUEUED_UPLOAD_CUBIN")
                .expect("set FLARE_TEST_QUEUED_UPLOAD_CUBIN to the prepared queued_upload cubin")).unwrap();
            let module = stream.load_module(&image).unwrap();
            let kernels = QueuedCopy::resolve(|name| module.function(name)).unwrap();
            let flag = stream.mapped_host_buffer(4).unwrap();
            let mut rows = stream.mapped_host_buffer(BYTES).unwrap();
            let actual = stream.host_buffer(BYTES).unwrap();
            let flag_address = stream.mapped_address(&flag).unwrap();
            let rows_address = stream.mapped_address(&rows).unwrap();
            let done = stream.event().unwrap();
            // SAFETY: CUDA page-aligns this live, four-byte mapped flag.
            let ready = unsafe { AtomicU32::from_ptr(flag.address() as *mut u32) };
            for generation in [1u32, 2, 0x80000001, u32::MAX, 1] {
                ready.store(generation.wrapping_add(1), Ordering::Release);
                rows.bytes_mut().fill(0x5a);
                // SAFETY: These allocations stay live through the event. The exact
                // generation gates all GPU reads of the source, including on wraparound.
                unsafe {
                    kernels
                        .wait_for_rows(&stream, flag_address, generation)
                        .unwrap();
                    kernels
                        .copy(&stream, dst as usize, rows_address, BYTES)
                        .unwrap();
                    stream.download(&actual, dst as usize, BYTES).unwrap();
                }
                stream.record(&done).unwrap();
                std::thread::sleep(Duration::from_millis(25));
                let passed_stale_generation = done.completed().unwrap();
                for (i, byte) in rows.bytes_mut().iter_mut().enumerate() {
                    *byte = (i as u8).wrapping_add(generation as u8);
                }
                ready.store(generation, Ordering::Release);
                done.synchronize().unwrap();
                assert!(!passed_stale_generation);
                assert_eq!(actual.bytes(), rows.bytes());
            }
        }
        // SAFETY: The stream has completed and its owners have been dropped.
        unsafe {
            driver.check("cuMemFree_v2", (driver.free)(dst)).unwrap();
            driver
                .check("cuCtxDestroy_v2", (driver.context_destroy)(ctx))
                .unwrap();
        }
    }
}
