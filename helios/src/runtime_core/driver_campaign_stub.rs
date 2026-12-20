// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0

//! Test-only stub CUDA driver used by CPU replay tests without libcuda.

use super::*;
use libloading::Library;

unsafe extern "C" fn stub_device_attribute(out: *mut c_int, _attribute: c_int, _device: c_int) -> c_int {
    if !out.is_null() {
        // REPORTED SM count (MULTIPROCESSOR_COUNT = 16).
        unsafe { *out = 132; }
    }
    0
}

static GRAPH_ATTRIBUTE_CALLS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static PREFERRED_ATTRIBUTE_CALLS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

unsafe extern "C" fn stub_graph_attribute(_node: Handle, id: c_int, _value: *const c_void) -> c_int {
    GRAPH_ATTRIBUTE_CALLS.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    if id == 11 {
        PREFERRED_ATTRIBUTE_CALLS.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        // Simulate stock R580 libcuda rejecting attribute 11.
        return 1;
    }
    0
}

unsafe extern "C" fn stub_graph_create(out: *mut Handle, _flags: c_uint) -> c_int {
    if !out.is_null() {
        unsafe { *out = std::ptr::dangling_mut(); }
    }
    0
}

unsafe extern "C" fn stub_graph_kernel(out: *mut Handle, _graph: Handle, _deps: *const Handle, _count: usize, _params: *const KernelParams) -> c_int {
    if !out.is_null() {
        unsafe { *out = std::ptr::dangling_mut(); }
    }
    0
}

static COPY_CALLS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static COPY_SRC_MEMORY_TYPE: std::sync::atomic::AtomicI32 = std::sync::atomic::AtomicI32::new(-1);
static COPY_SRC_HOST: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static COPY_SRC_DEVICE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static COPY_DST_MEMORY_TYPE: std::sync::atomic::AtomicI32 = std::sync::atomic::AtomicI32::new(-1);
static COPY_DST_HOST: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static COPY_DST_DEVICE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

unsafe extern "C" fn stub_graph_copy(
    out: *mut Handle,
    _graph: Handle,
    _deps: *const Handle,
    _count: usize,
    params: *const CopyParams,
    _context: Handle,
) -> c_int {
    COPY_CALLS.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    if !params.is_null() {
        let params = unsafe { &*params };
        COPY_SRC_MEMORY_TYPE.store(params.source.memory_type, std::sync::atomic::Ordering::SeqCst);
        COPY_SRC_HOST.store(params.source.host as usize, std::sync::atomic::Ordering::SeqCst);
        COPY_SRC_DEVICE.store(params.source.device, std::sync::atomic::Ordering::SeqCst);
        COPY_DST_MEMORY_TYPE.store(params.destination.memory_type, std::sync::atomic::Ordering::SeqCst);
        COPY_DST_HOST.store(params.destination.host as usize, std::sync::atomic::Ordering::SeqCst);
        COPY_DST_DEVICE.store(params.destination.device, std::sync::atomic::Ordering::SeqCst);
    }
    if !out.is_null() {
        unsafe { *out = std::ptr::dangling_mut(); }
    }
    0
}

pub(crate) fn copy_endpoint_snapshot() -> (usize, i32, usize, u64, i32, usize, u64) {
    use std::sync::atomic::Ordering::SeqCst;
    (
        COPY_CALLS.load(SeqCst),
        COPY_SRC_MEMORY_TYPE.load(SeqCst),
        COPY_SRC_HOST.load(SeqCst),
        COPY_SRC_DEVICE.load(SeqCst),
        COPY_DST_MEMORY_TYPE.load(SeqCst),
        COPY_DST_HOST.load(SeqCst),
        COPY_DST_DEVICE.load(SeqCst),
    )
}

pub(crate) fn reset_copy_endpoint_snapshot() {
    use std::sync::atomic::Ordering::SeqCst;
    COPY_CALLS.store(0, SeqCst);
    COPY_SRC_MEMORY_TYPE.store(-1, SeqCst);
    COPY_SRC_HOST.store(0, SeqCst);
    COPY_SRC_DEVICE.store(0, SeqCst);
    COPY_DST_MEMORY_TYPE.store(-1, SeqCst);
    COPY_DST_HOST.store(0, SeqCst);
    COPY_DST_DEVICE.store(0, SeqCst);
}

unsafe extern "C" fn stub_graph_instantiate(out: *mut Handle, _graph: Handle, _flags: u64) -> c_int {
    if !out.is_null() {
        unsafe { *out = std::ptr::dangling_mut(); }
    }
    0
}

pub(crate) fn graph_attribute_call_counts() -> (usize, usize) {
    (
        GRAPH_ATTRIBUTE_CALLS.load(std::sync::atomic::Ordering::SeqCst),
        PREFERRED_ATTRIBUTE_CALLS.load(std::sync::atomic::Ordering::SeqCst),
    )
}

pub(crate) fn reset_graph_attribute_call_counts() {
    GRAPH_ATTRIBUTE_CALLS.store(0, std::sync::atomic::Ordering::SeqCst);
    PREFERRED_ATTRIBUTE_CALLS.store(0, std::sync::atomic::Ordering::SeqCst);
}
unsafe extern "C" fn stub_init(_p0: c_uint) -> c_int {
    0
}
unsafe extern "C" fn stub_device(_p0: *mut c_int, _p1: c_int) -> c_int {
    0
}
unsafe extern "C" fn stub_device_count(_p0: *mut c_int) -> c_int {
    0
}
unsafe extern "C" fn stub_device_uuid(_p0: *mut [u8; 16], _p1: c_int) -> c_int {
    0
}
unsafe extern "C" fn stub_device_total_memory(_p0: *mut usize, _p1: c_int) -> c_int {
    0
}
unsafe extern "C" fn stub_device_pci_bus_id(_p0: *mut c_char, _p1: c_int, _p2: c_int) -> c_int {
    0
}
unsafe extern "C" fn stub_primary_ctx_retain(_p0: *mut Handle, _p1: c_int) -> c_int {
    0
}
unsafe extern "C" fn stub_primary_ctx_release(_p0: c_int) -> c_int {
    0
}
unsafe extern "C" fn stub_primary_ctx_set_flags(_p0: c_int, _p1: c_uint) -> c_int {
    0
}
unsafe extern "C" fn stub_context_create(_p0: *mut Handle, _p1: c_uint, _p2: c_int) -> c_int {
    0
}
unsafe extern "C" fn stub_context_set(_p0: Handle) -> c_int {
    0
}
unsafe extern "C" fn stub_context_pop(_p0: *mut Handle) -> c_int {
    0
}
unsafe extern "C" fn stub_context_get(_p0: *mut Handle) -> c_int {
    0
}
unsafe extern "C" fn stub_context_sync() -> c_int {
    0
}
unsafe extern "C" fn stub_context_destroy(_p0: Handle) -> c_int {
    0
}
unsafe extern "C" fn stub_ctx_get_stream_priority_range(_p0: *mut c_int, _p1: *mut c_int) -> c_int {
    0
}
unsafe extern "C" fn stub_context_limit(_p0: c_int, _p1: usize) -> c_int {
    0
}
unsafe extern "C" fn stub_context_get_limit(_p0: *mut usize, _p1: c_int) -> c_int {
    0
}
unsafe extern "C" fn stub_context_cache(_p0: c_int) -> c_int {
    0
}
unsafe extern "C" fn stub_allocate(_p0: *mut u64, _p1: usize) -> c_int {
    0
}
unsafe extern "C" fn stub_memory_info(_p0: *mut usize, _p1: *mut usize) -> c_int {
    0
}
unsafe extern "C" fn stub_free(_p0: u64) -> c_int {
    0
}
unsafe extern "C" fn stub_reserve(_p0: *mut u64, _p1: usize, _p2: usize, _p3: u64, _p4: u64) -> c_int {
    0
}
unsafe extern "C" fn stub_release_address(_p0: u64, _p1: usize) -> c_int {
    0
}
unsafe extern "C" fn stub_physical_create(_p0: *mut u64, _p1: usize, _p2: *const AllocationProperties, _p3: u64) -> c_int {
    0
}
unsafe extern "C" fn stub_physical_release(_p0: u64) -> c_int {
    0
}
unsafe extern "C" fn stub_physical_retain(_p0: *mut u64, _p1: *mut c_void) -> c_int {
    0
}
unsafe extern "C" fn stub_granularity(_p0: *mut usize, _p1: *const AllocationProperties, _p2: c_int) -> c_int {
    0
}
unsafe extern "C" fn stub_map(_p0: u64, _p1: usize, _p2: usize, _p3: u64, _p4: u64) -> c_int {
    0
}
unsafe extern "C" fn stub_unmap(_p0: u64, _p1: usize) -> c_int {
    0
}
unsafe extern "C" fn stub_access(_p0: u64, _p1: usize, _p2: *const Access, _p3: usize) -> c_int {
    0
}
unsafe extern "C" fn stub_host_register(_p0: Handle, _p1: usize, _p2: c_uint) -> c_int {
    0
}
unsafe extern "C" fn stub_host_unregister(_p0: Handle) -> c_int {
    0
}
unsafe extern "C" fn stub_host_device(_p0: *mut u64, _p1: Handle, _p2: c_uint) -> c_int {
    0
}
unsafe extern "C" fn stub_host_allocate(_p0: *mut Handle, _p1: usize, _p2: c_uint) -> c_int {
    0
}
unsafe extern "C" fn stub_host_free(_p0: Handle) -> c_int {
    0
}
unsafe extern "C" fn stub_upload(_p0: u64, _p1: *const c_void, _p2: usize) -> c_int {
    0
}
unsafe extern "C" fn stub_upload_async(_p0: u64, _p1: *const c_void, _p2: usize, _p3: Handle) -> c_int {
    0
}
unsafe extern "C" fn stub_upload_2d_async(_p0: *const Copy2D, _p1: Handle) -> c_int {
    0
}
unsafe extern "C" fn stub_stream_create(_p0: *mut Handle, _p1: c_uint) -> c_int {
    0
}
unsafe extern "C" fn stub_stream_create_with_priority(_p0: *mut Handle, _p1: c_uint, _p2: c_int) -> c_int {
    0
}
unsafe extern "C" fn stub_stream_wait_event(_p0: Handle, _p1: Handle, _p2: c_uint) -> c_int {
    0
}
unsafe extern "C" fn stub_stream_query(_p0: Handle) -> c_int {
    0
}
unsafe extern "C" fn stub_stream_sync(_p0: Handle) -> c_int {
    0
}
unsafe extern "C" fn stub_stream_destroy(_p0: Handle) -> c_int {
    0
}
unsafe extern "C" fn stub_stream_begin_capture(_p0: Handle, _p1: c_int) -> c_int {
    0
}
unsafe extern "C" fn stub_stream_end_capture(_p0: Handle, _p1: *mut Handle) -> c_int {
    0
}
unsafe extern "C" fn stub_event_create(_p0: *mut Handle, _p1: c_uint) -> c_int {
    0
}
unsafe extern "C" fn stub_event_record(_p0: Handle, _p1: Handle) -> c_int {
    0
}
unsafe extern "C" fn stub_event_query(_p0: Handle) -> c_int {
    0
}
unsafe extern "C" fn stub_event_sync(_p0: Handle) -> c_int {
    0
}
unsafe extern "C" fn stub_event_destroy(_p0: Handle) -> c_int {
    0
}
unsafe extern "C" fn stub_download(_p0: *mut c_void, _p1: u64, _p2: usize) -> c_int {
    0
}
unsafe extern "C" fn stub_download_async(_p0: *mut c_void, _p1: u64, _p2: usize, _p3: Handle) -> c_int {
    0
}
unsafe extern "C" fn stub_zero(_p0: u64, _p1: u8, _p2: usize) -> c_int {
    0
}
unsafe extern "C" fn stub_memset_d8_async(_p0: u64, _p1: u8, _p2: usize, _p3: Handle) -> c_int {
    0
}
unsafe extern "C" fn stub_memset_d16_async(_p0: u64, _p1: u16, _p2: usize, _p3: Handle) -> c_int {
    0
}
unsafe extern "C" fn stub_memset_d32_async(_p0: u64, _p1: c_uint, _p2: usize, _p3: Handle) -> c_int {
    0
}
unsafe extern "C" fn stub_memset_d2d8_async(_p0: u64, _p1: usize, _p2: u8, _p3: usize, _p4: usize, _p5: Handle) -> c_int {
    0
}
unsafe extern "C" fn stub_memset_d2d16_async(_p0: u64, _p1: usize, _p2: u16, _p3: usize, _p4: usize, _p5: Handle) -> c_int {
    0
}
unsafe extern "C" fn stub_memset_d2d32_async(_p0: u64, _p1: usize, _p2: c_uint, _p3: usize, _p4: usize, _p5: Handle) -> c_int {
    0
}
unsafe extern "C" fn stub_module_load(_p0: *mut Handle, _p1: *const c_void) -> c_int {
    0
}
unsafe extern "C" fn stub_module_global(_p0: *mut u64, _p1: *mut usize, _p2: Handle, _p3: *const c_char) -> c_int {
    0
}
unsafe extern "C" fn stub_module_unload(_p0: Handle) -> c_int {
    0
}
unsafe extern "C" fn stub_function(_p0: *mut Handle, _p1: Handle, _p2: *const c_char) -> c_int {
    0
}
unsafe extern "C" fn stub_parameter_info(_p0: Handle, _p1: usize, _p2: *mut usize, _p3: *mut usize) -> c_int {
    0
}
unsafe extern "C" fn stub_function_attribute(_p0: Handle, _p1: c_int, _p2: c_int) -> c_int {
    0
}
unsafe extern "C" fn stub_function_get_attribute(_p0: *mut c_int, _p1: c_int, _p2: Handle) -> c_int {
    0
}
unsafe extern "C" fn stub_function_load(_p0: Handle) -> c_int {
    0
}
unsafe extern "C" fn stub_occupancy(_p0: *mut c_int, _p1: Handle, _p2: c_int, _p3: usize) -> c_int {
    0
}
unsafe extern "C" fn stub_graph_upload(_p0: Handle, _p1: Handle) -> c_int {
    0
}
unsafe extern "C" fn stub_graph_launch(_p0: Handle, _p1: Handle) -> c_int {
    0
}
unsafe extern "C" fn stub_graph_destroy(_p0: Handle) -> c_int {
    0
}
unsafe extern "C" fn stub_graph_kernel_params(_p0: Handle, _p1: *const KernelParams) -> c_int {
    0
}
unsafe extern "C" fn stub_graph_memset(_p0: *mut Handle, _p1: Handle, _p2: *const Handle, _p3: usize, _p4: *const MemsetParams, _p5: Handle) -> c_int {
    0
}
unsafe extern "C" fn stub_graph_empty(_p0: *mut Handle, _p1: Handle, _p2: *const Handle, _p3: usize) -> c_int {
    0
}
unsafe extern "C" fn stub_graph_child(_p0: *mut Handle, _p1: Handle, _p2: *const Handle, _p3: usize, _p4: Handle) -> c_int {
    0
}
unsafe extern "C" fn stub_graph_event_wait(_p0: *mut Handle, _p1: Handle, _p2: *const Handle, _p3: usize, _p4: Handle) -> c_int {
    0
}
unsafe extern "C" fn stub_graph_batch_mem_op(_p0: *mut Handle, _p1: Handle, _p2: *const Handle, _p3: usize, _p4: *const BatchMemOpNodeParams) -> c_int {
    0
}
unsafe extern "C" fn stub_graph_edges(_p0: Handle, _p1: *const Handle, _p2: *const Handle, _p3: *const [u8; 8], _p4: usize) -> c_int {
    0
}
unsafe extern "C" fn stub_executable_destroy(_p0: Handle) -> c_int {
    0
}
unsafe extern "C" fn stub_tensor_map_replace(_p0: *mut TensorMap, _p1: *mut c_void) -> c_int {
    0
}
unsafe extern "C" fn stub_error_name(_p0: c_int, _p1: *mut *const c_char) -> c_int {
    0
}
unsafe extern "C" fn stub_error_string(_p0: c_int, _p1: *mut *const c_char) -> c_int {
    0
}

pub(crate) fn stub_driver() -> Driver {
    let library: &'static Library = Box::leak(Box::new(unsafe {
        Library::new("libc.so.6").expect("load libc for stub driver")
    }));
    Driver {
        _library: library,
        green_ctx: None,
        stream_write_value64: None,
        occupancy_max_potential_cluster_size: None,
        occupancy_max_active_clusters: None,
        init: stub_init,
        device: stub_device,
        device_count: stub_device_count,
        device_uuid: stub_device_uuid,
        device_total_memory: stub_device_total_memory,
        device_pci_bus_id: stub_device_pci_bus_id,
        device_attribute: stub_device_attribute,
        primary_ctx_retain: stub_primary_ctx_retain,
        primary_ctx_release: stub_primary_ctx_release,
        primary_ctx_set_flags: stub_primary_ctx_set_flags,
        context_create: stub_context_create,
        context_set: stub_context_set,
        context_pop: stub_context_pop,
        context_get: stub_context_get,
        context_sync: stub_context_sync,
        context_destroy: stub_context_destroy,
        ctx_get_stream_priority_range: stub_ctx_get_stream_priority_range,
        context_limit: stub_context_limit,
        context_get_limit: stub_context_get_limit,
        context_cache: stub_context_cache,
        allocate: stub_allocate,
        memory_info: stub_memory_info,
        free: stub_free,
        reserve: stub_reserve,
        release_address: stub_release_address,
        physical_create: stub_physical_create,
        physical_release: stub_physical_release,
        physical_retain: stub_physical_retain,
        granularity: stub_granularity,
        map: stub_map,
        unmap: stub_unmap,
        access: stub_access,
        host_register: stub_host_register,
        host_unregister: stub_host_unregister,
        host_device: stub_host_device,
        host_allocate: stub_host_allocate,
        host_free: stub_host_free,
        upload: stub_upload,
        upload_async: stub_upload_async,
        upload_2d_async: stub_upload_2d_async,
        stream_create: stub_stream_create,
        stream_create_with_priority: stub_stream_create_with_priority,
        stream_wait_event: stub_stream_wait_event,
        stream_query: stub_stream_query,
        stream_sync: stub_stream_sync,
        stream_destroy: stub_stream_destroy,
        stream_begin_capture: stub_stream_begin_capture,
        stream_end_capture: stub_stream_end_capture,
        event_create: stub_event_create,
        event_record: stub_event_record,
        event_query: stub_event_query,
        event_sync: stub_event_sync,
        event_destroy: stub_event_destroy,
        download: stub_download,
        download_async: stub_download_async,
        zero: stub_zero,
        memset_d8_async: stub_memset_d8_async,
        memset_d16_async: stub_memset_d16_async,
        memset_d32_async: stub_memset_d32_async,
        memset_d2d8_async: stub_memset_d2d8_async,
        memset_d2d16_async: stub_memset_d2d16_async,
        memset_d2d32_async: stub_memset_d2d32_async,
        module_load: stub_module_load,
        module_global: stub_module_global,
        module_unload: stub_module_unload,
        function: stub_function,
        parameter_info: stub_parameter_info,
        function_attribute: stub_function_attribute,
        function_get_attribute: stub_function_get_attribute,
        function_load: stub_function_load,
        occupancy: stub_occupancy,
        graph_upload: stub_graph_upload,
        graph_launch: stub_graph_launch,
        graph_create: stub_graph_create,
        graph_destroy: stub_graph_destroy,
        graph_kernel: stub_graph_kernel,
        graph_kernel_params: stub_graph_kernel_params,
        graph_memset: stub_graph_memset,
        graph_copy: stub_graph_copy,
        graph_empty: stub_graph_empty,
        graph_child: stub_graph_child,
        graph_event_wait: stub_graph_event_wait,
        graph_batch_mem_op: stub_graph_batch_mem_op,
        graph_attribute: stub_graph_attribute,
        graph_edges: stub_graph_edges,
        graph_instantiate: stub_graph_instantiate,
        executable_destroy: stub_executable_destroy,
        tensor_map_replace: stub_tensor_map_replace,
        error_name: stub_error_name,
        error_string: stub_error_string,
    }
}
