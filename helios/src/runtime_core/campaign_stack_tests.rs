// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0

//! Campaign CPU tests for stack sizing (T011), MappedHost registration/copy (T012),
//! and replay of default preferred-cluster attributes (T015).

use super::*;
use prost::Message;

// ---------------------------------------------------------------------------
// Synthetic ELF64 cubin builder for T011 (mirrors stack_limit.rs test helper).
// ---------------------------------------------------------------------------

const SHT_SYMTAB: u32 = 2;
const SHT_NOBITS: u32 = 8;
const SHT_CUDA_INFO: u32 = 0x7000_0000;
const SHT_CUDA_CALLGRAPH: u32 = 0x7000_0001;
const EIFMT_SVAL: u8 = 4;
const EIATTR_EXTERNS: u8 = 0x0f;
const EIATTR_FRAME_SIZE: u8 = 0x11;
const EIATTR_MIN_STACK_SIZE: u8 = 0x12;
const CG_DIRECT_SENTINEL: u32 = 0xffff_ffff;
const STB_GLOBAL: u8 = 1;
const STT_FUNC: u8 = 2;

type FnInfoAttrs<'a> = (&'a str, &'a [(u8, &'a [u8])]);

struct TestCubin<'a> {
    symbols: &'a [(&'a str, u8, u16)],
    records: &'a [(u8, u32, u32)],
    calls: &'a [(u32, u32)],
    fn_infos: &'a [FnInfoAttrs<'a>],
}

fn build_cubin(spec: &TestCubin<'_>) -> Vec<u8> {
    let mut strtab = vec![0u8];
    let mut symtab = vec![0u8; 24];
    for &(name, info, shndx) in spec.symbols {
        let offset = strtab.len() as u32;
        strtab.extend_from_slice(name.as_bytes());
        strtab.push(0);
        let mut entry = [0u8; 24];
        entry[0..4].copy_from_slice(&offset.to_le_bytes());
        entry[4] = info;
        entry[6..8].copy_from_slice(&shndx.to_le_bytes());
        symtab.extend_from_slice(&entry);
    }
    let mut info = Vec::new();
    info.extend_from_slice(&[1, 0x04, 0, 0]);
    for &(attribute, symbol, bytes) in spec.records {
        info.extend_from_slice(&[EIFMT_SVAL, attribute, 8, 0]);
        info.extend_from_slice(&symbol.to_le_bytes());
        info.extend_from_slice(&bytes.to_le_bytes());
    }
    let mut callgraph = Vec::new();
    for &(caller, callee) in spec.calls {
        callgraph.extend_from_slice(&caller.to_le_bytes());
        callgraph.extend_from_slice(&callee.to_le_bytes());
    }
    let mut shstrtab = vec![0u8];
    let mut add_name = |name: &str| -> u32 {
        let offset = shstrtab.len() as u32;
        shstrtab.extend_from_slice(name.as_bytes());
        shstrtab.push(0);
        offset
    };
    let mut sections: Vec<(u32, u32, u32, Vec<u8>, u64)> = vec![
        (0, 0, 0, vec![], 0),
        (add_name(".strtab"), 3, 0, strtab.clone(), strtab.len() as u64),
        (add_name(".symtab"), SHT_SYMTAB, 1, symtab.clone(), symtab.len() as u64),
        (add_name(".nv.info"), SHT_CUDA_INFO, 0, info.clone(), info.len() as u64),
    ];
    if !callgraph.is_empty() {
        sections.push((
            add_name(".nv.callgraph"),
            SHT_CUDA_CALLGRAPH,
            0,
            callgraph.clone(),
            callgraph.len() as u64,
        ));
    }
    for &(fn_name, attrs) in spec.fn_infos {
        let mut fn_info = Vec::new();
        for &(attr, payload) in attrs {
            fn_info.extend_from_slice(&[EIFMT_SVAL, attr]);
            fn_info.extend_from_slice(&(payload.len() as u16).to_le_bytes());
            fn_info.extend_from_slice(payload);
        }
        sections.push((
            add_name(&format!(".nv.info.{fn_name}")),
            SHT_CUDA_INFO,
            0,
            fn_info.clone(),
            fn_info.len() as u64,
        ));
    }
    let _ = SHT_NOBITS;
    let shstr_index = sections.len() as u16;
    let shstr_name = add_name(".shstrtab");
    sections.push((shstr_name, 3, 0, shstrtab.clone(), shstrtab.len() as u64));

    let mut image = vec![0u8; 64];
    image[0..4].copy_from_slice(b"\x7fELF");
    image[4] = 2;
    image[5] = 1;
    let mut offsets = Vec::with_capacity(sections.len());
    for (_, _, _, data, _) in &sections {
        offsets.push(image.len() as u64);
        image.extend_from_slice(data);
    }
    let table = image.len() as u64;
    for ((name, kind, link, _, size), offset) in sections.into_iter().zip(offsets) {
        let mut header = [0u8; 64];
        header[0..4].copy_from_slice(&name.to_le_bytes());
        header[4..8].copy_from_slice(&kind.to_le_bytes());
        header[24..32].copy_from_slice(&offset.to_le_bytes());
        header[32..40].copy_from_slice(&size.to_le_bytes());
        header[40..44].copy_from_slice(&link.to_le_bytes());
        image.extend_from_slice(&header);
    }
    image[0x28..0x30].copy_from_slice(&table.to_le_bytes());
    image[0x3a..0x3c].copy_from_slice(&64u16.to_le_bytes());
    image[0x3c..0x3e].copy_from_slice(&(shstr_index + 1).to_le_bytes());
    image[0x3e..0x40].copy_from_slice(&shstr_index.to_le_bytes());
    image
}

fn stack_need_for(image: &[u8], symbol: &str) -> stack_limit::StackNeed {
    let needs = stack_limit::kernel_stack_needs(image).expect("cubin stack analysis");
    stack_limit::registered_stack_need([(symbol, Ok(&needs))])
}

fn assert_bounded(need: &stack_limit::StackNeed, expected: u64, context: &str) {
    match need {
        stack_limit::StackNeed::Bounded { bytes, .. } => {
            assert_eq!(*bytes, expected, "{context}: bounded stack bytes")
        }
        other => panic!("{context}: expected bounded stack need {expected}, got {other:?}"),
    }
}

fn assert_auto_preserves_recorded(
    need: &stack_limit::StackNeed,
    context: &str,
) {
    let recorded = [[stack_limit::STACK_LIMIT_ID, 1024]];
    match stack_limit::automatic_stack_limit(&recorded, 0, need, None) {
        Ok(None) => {}
        Ok(Some(auto)) => panic!(
            "{context}: expected recorded stack limit to be preserved, got target {}",
            auto.target
        ),
        Err(error) => panic!("{context}: automatic stack limit failed: {error}"),
    }
}

#[test]
fn t011_vprintf_extern_is_bounded_and_preserves_recorded_stack_limit() {
    for (externs, direct) in [(true, false), (false, true), (true, true)] {
        for (external, bounded) in [("vprintf", true), ("unknown_external", false)] {
            let mut calls = vec![(0, CG_DIRECT_SENTINEL), (1, 2)];
            if direct {
                calls.push((2, 3));
            }
            let external_index = 3u32.to_le_bytes();
            let helper_info = [(EIATTR_EXTERNS, external_index.as_slice())];
            let image = build_cubin(&TestCubin {
                symbols: &[
                    ("entry", (STB_GLOBAL << 4) | STT_FUNC, 1),
                    ("helper", (STB_GLOBAL << 4) | STT_FUNC, 1),
                    (external, (STB_GLOBAL << 4) | STT_FUNC, 0),
                ],
                records: &[
                    (EIATTR_MIN_STACK_SIZE, 1, 32),
                    (EIATTR_FRAME_SIZE, 1, 32),
                    (EIATTR_MIN_STACK_SIZE, 2, 80),
                    (EIATTR_FRAME_SIZE, 2, 80),
                ],
                calls: &calls,
                fn_infos: &[("helper", if externs { &helper_info } else { &[] })],
            });
            let context = format!("{external} externs={externs} direct={direct}");
            for (symbol, expected) in [("entry", 112), ("helper", 80)] {
                let need = stack_need_for(&image, symbol);
                if bounded {
                    assert_bounded(&need, expected, &format!("{context} registered={symbol}"));
                    if external == "vprintf" {
                        assert_auto_preserves_recorded(
                            &need,
                            &format!("{context} registered={symbol}"),
                        );
                    }
                } else {
                    assert!(
                        matches!(need, stack_limit::StackNeed::Unbounded(_)),
                        "{context} registered={symbol}: expected unresolved extern rejection, got {need:?}"
                    );
                }
            }
        }
    }
}

#[test]
fn t011_defined_vprintf_analyzed_and_recursive_callers_still_reject() {
    // A *defined* function named vprintf is ordinary device code and its frame is counted.
    let defined = build_cubin(&TestCubin {
        symbols: &[
            ("entry", (STB_GLOBAL << 4) | STT_FUNC, 1),
            ("vprintf", (STB_GLOBAL << 4) | STT_FUNC, 1),
        ],
        records: &[
            (EIATTR_MIN_STACK_SIZE, 1, 32),
            (EIATTR_FRAME_SIZE, 1, 32),
            (EIATTR_MIN_STACK_SIZE, 2, 80),
            (EIATTR_FRAME_SIZE, 2, 80),
        ],
        calls: &[(0, CG_DIRECT_SENTINEL), (1, 2)],
        fn_infos: &[],
    });
    let need = stack_need_for(&defined, "entry");
    assert_bounded(&need, 112, "defined vprintf");
    // Defined vprintf is not the driver compatibility exception, so lowering remains allowed.
    let recorded = [[stack_limit::STACK_LIMIT_ID, 1024]];
    let auto = stack_limit::automatic_stack_limit(&recorded, 0, &need, None)
        .expect("defined vprintf analysis must size")
        .expect("defined vprintf lowers to the analyzed requirement");
    assert_eq!(auto.target, 128);

    // Reachable recursion with a vprintf edge must still fail closed.
    let recursive = build_cubin(&TestCubin {
        symbols: &[
            ("entry", (STB_GLOBAL << 4) | STT_FUNC, 1),
            ("vprintf", (STB_GLOBAL << 4) | STT_FUNC, 0),
        ],
        records: &[
            (EIATTR_MIN_STACK_SIZE, 1, 32),
            (EIATTR_FRAME_SIZE, 1, 32),
        ],
        calls: &[(0, CG_DIRECT_SENTINEL), (1, 1), (1, 2)],
        fn_infos: &[],
    });
    let recursive_need = stack_need_for(&recursive, "entry");
    assert!(
        matches!(recursive_need, stack_limit::StackNeed::Unbounded(_)),
        "recursive vprintf caller must stay unbounded, got {recursive_need:?}"
    );
}

// ---------------------------------------------------------------------------
// T012: MappedHost registration chunk boundaries must not split allocations.
// ---------------------------------------------------------------------------

#[test]
fn t012a_registration_chunks_do_not_split_straddling_mapped_host_allocation() {
    // Exercise the real MappedHost reservation/finalization path on CPU: reserve one
    // page-aligned allocation straddling a 512 MiB registration boundary, then assert
    // the emitted registration chunks never cut through the allocation.
    let boundary = 0x1000_0000_0000u64; // 1 TiB, aligned to 512 MiB
    let nbytes = 16usize << 20;
    let start = boundary - (8usize << 20) as u64;
    let allocation = format::Allocation {
        name: "mapped".into(),
        nbytes,
        alignment: 2 << 20,
        file: None,
        data_spans: vec![[0, nbytes]],
        sources: vec![],
        relocations: vec![],
        address: Some(start),
        memory: Memory::MappedHost,
        sizing: None,
    };
    let core = Core {
        resources: HashMap::new(),
        architecture: [8, 9],
        allocations: vec![allocation],
        modules: vec![],
        functions: vec![],
        graphs: vec![],
        reservations: vec![],
        execution: None,
        context: format::Context {
            flags: 0,
            cache: 0,
            limits: vec![],
        },
        events: vec![],
        external_extents: vec![],
        strided_initializers: vec![],
    };
    let peer_readers = HashMap::new();
    let existing = HashMap::new();
    let cancel = std::sync::atomic::AtomicBool::new(false);
    let reserved = unsafe {
        reserve_mapped_host_vmas(&peer_readers, &existing, &core, &cancel)
    }
    .expect("reserve mapped host VMA");
    let (outcome, pending) = unsafe {
        finalize_mapped_host_vmas_with_spawner(
            reserved,
            false,
            &existing,
            &core,
            1,
            &cancel,
            #[cfg(target_os = "linux")]
            false,
            |_scope, _worker, _work| Ok(()),
        )
    }
    .expect("finalize mapped host VMA");
    let chunks = pending.chunks.clone();
    let total: usize = chunks.iter().map(|&(_, bytes, _)| bytes).sum();
    let first = chunks.first().map(|&(addr, _, _)| addr);
    assert_eq!(first, Some(start), "chunks={chunks:?}");
    assert_eq!(total, nbytes, "chunks={chunks:?}");
    for &(addr, bytes, _) in &chunks[..chunks.len() - 1] {
        let chunk_boundary = addr + bytes as u64;
        assert!(
            !(start < chunk_boundary && chunk_boundary < start + nbytes as u64),
            "registration boundary {chunk_boundary:#x} splits MappedHost allocation \
             [{start:#x}, {:#x}); chunks={chunks:?}",
            start + nbytes as u64
        );
    }
    assert_eq!(
        chunks.len(),
        1,
        "a 16 MiB allocation straddling a 512 MiB boundary must stay in one registration chunk: {chunks:?}"
    );
    for (addr, bytes) in outcome.mappings {
        unsafe {
            libc::munmap(addr as Handle, bytes);
        }
    }
}

// ---------------------------------------------------------------------------
// T012b: Node::Copy over host-registered MappedHost uses CU_MEMORYTYPE_HOST.
// ---------------------------------------------------------------------------

fn copy_node_frame(source: &str, destination: &str, nbytes: u64) -> Vec<u8> {
    let msg = protobuf::wire::Node {
        operation: Some(protobuf::wire::node::Operation::Copy(
            protobuf::wire::Copy {
                source: Some(protobuf::wire::Reference {
                    allocation: source.into(),
                    offset: 0,
                }),
                destination: Some(protobuf::wire::Reference {
                    allocation: destination.into(),
                    offset: 0,
                }),
                nbytes,
            },
        )),
    }
    .encode_to_vec();
    let mut framed = Vec::with_capacity(4 + msg.len());
    framed.extend_from_slice(&(msg.len() as u32).to_le_bytes());
    framed.extend_from_slice(&msg);
    framed
}

fn copy_graph_core(source: &str, destination: &str, source_mem: Memory, destination_mem: Memory) -> Core {
    let make_alloc = |name: &str, address: u64, memory: Memory| format::Allocation {
        name: name.into(),
        nbytes: 4096,
        alignment: 4096,
        file: None,
        data_spans: vec![],
        sources: vec![],
        relocations: vec![],
        address: Some(address),
        memory,
        sizing: None,
    };
    Core {
        resources: HashMap::new(),
        architecture: [8, 9],
        allocations: vec![
            make_alloc(source, 0x1000_0000, source_mem),
            make_alloc(destination, 0x2000_0000, destination_mem),
        ],
        modules: vec![],
        functions: vec![],
        graphs: vec![format::Graph {
            name: "g".into(),
            flags: 0,
            resource: "g".into(),
            node_count: 1,
            edge_count: 0,
            functions: vec![],
            min_compute_sms: 0,
            max_cluster_size: 0,
        }],
        reservations: vec![],
        execution: None,
        context: format::Context {
            flags: 0,
            cache: 0,
            limits: vec![],
        },
        events: vec![],
        external_extents: vec![],
        strided_initializers: vec![],
    }
}

fn copy_storage(name: &str, address: u64, memory: Memory) -> (String, Storage) {
    (
        name.into(),
        Storage {
            base: address,
            address,
            nbytes: 4096,
            memory,
            fixed: memory != Memory::Device,
            mappings: Vec::new(),
        },
    )
}

static COPY_ENDPOINT_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[test]
fn t012b_copy_endpoint_uses_host_memory_type_for_registered_mapped_host() {
    use driver::driver_campaign_stub::{
        copy_endpoint_snapshot, reset_copy_endpoint_snapshot, stub_driver,
    };
    let _guard = COPY_ENDPOINT_TEST_LOCK
        .lock()
        .unwrap_or_else(|error| error.into_inner());

    let files = MemoryFiles(HashMap::from([(
        "g".into(),
        copy_node_frame("host_alloc", "dev_alloc", 1024),
    )]));
    let core = copy_graph_core("host_alloc", "dev_alloc", Memory::MappedHost, Memory::Device);
    let phase = crate::startup::StartupProgress::silent().phase("T012b", Some(2));

    // Host-registered (non-VMM) MappedHost source: source endpoint must use
    // CU_MEMORYTYPE_HOST (1) with the host pointer; destination stays DEVICE (2).
    reset_copy_endpoint_snapshot();
    let mut resources = stub_resources(Arc::new(stub_driver()));
    resources.allocations = HashMap::from([
        copy_storage("host_alloc", 0x1000_0000, Memory::MappedHost),
        copy_storage("dev_alloc", 0x2000_0000, Memory::Device),
    ]);
    resources.host_vmm = false;
    let result = unsafe { resources.prepare_graphs(&files, &core, &phase) };
    assert!(result.is_ok(), "non-VMM copy replay failed: {}", result.err().map(|e| e.to_string()).unwrap_or_default());
    let (calls, src_type, src_host, src_device, dst_type, dst_host, dst_device) = copy_endpoint_snapshot();
    assert_eq!(calls, 1);
    assert_eq!(
        src_type,
        driver::CU_MEMORYTYPE_HOST as i32,
        "registered MappedHost copy source must use CU_MEMORYTYPE_HOST"
    );
    assert_eq!(src_host, 0x1000_0000);
    assert_eq!(src_device, 0);
    assert_eq!(dst_type, driver::CU_MEMORYTYPE_DEVICE as i32);
    assert_eq!(dst_host, 0);
    assert_eq!(dst_device, 0x2000_0000);

    // VMM-backed MappedHost source uses device-addressable endpoints (DEVICE type).
    reset_copy_endpoint_snapshot();
    let mut resources = stub_resources(Arc::new(stub_driver()));
    resources.allocations = HashMap::from([
        copy_storage("host_alloc", 0x1000_0000, Memory::MappedHost),
        copy_storage("dev_alloc", 0x2000_0000, Memory::Device),
    ]);
    resources.host_vmm = true;
    let result = unsafe { resources.prepare_graphs(&files, &core, &phase) };
    assert!(result.is_ok(), "VMM-mapped copy replay failed: {}", result.err().map(|e| e.to_string()).unwrap_or_default());
    let (calls, src_type, src_host, src_device, dst_type, dst_host, dst_device) = copy_endpoint_snapshot();
    assert_eq!(calls, 1);
    assert_eq!(src_type, driver::CU_MEMORYTYPE_DEVICE as i32);
    assert_eq!(src_host, 0);
    assert_eq!(src_device, 0x1000_0000);
    assert_eq!(dst_type, driver::CU_MEMORYTYPE_DEVICE as i32);
    assert_eq!(dst_host, 0);
    assert_eq!(dst_device, 0x2000_0000);
}

#[test]
fn t012c_copy_endpoint_uses_host_memory_type_for_mapped_host_destination() {
    use driver::driver_campaign_stub::{
        copy_endpoint_snapshot, reset_copy_endpoint_snapshot, stub_driver,
    };
    let _guard = COPY_ENDPOINT_TEST_LOCK
        .lock()
        .unwrap_or_else(|error| error.into_inner());

    let files = MemoryFiles(HashMap::from([(
        "g".into(),
        copy_node_frame("dev_alloc", "host_alloc", 1024),
    )]));
    let core = copy_graph_core("dev_alloc", "host_alloc", Memory::Device, Memory::MappedHost);
    let phase = crate::startup::StartupProgress::silent().phase("T012c", Some(2));

    // Registered (non-VMM) MappedHost destination: source stays DEVICE (2) while the
    // destination endpoint must use CU_MEMORYTYPE_HOST (1) with the host pointer.
    reset_copy_endpoint_snapshot();
    let mut resources = stub_resources(Arc::new(stub_driver()));
    resources.allocations = HashMap::from([
        copy_storage("dev_alloc", 0x2000_0000, Memory::Device),
        copy_storage("host_alloc", 0x1000_0000, Memory::MappedHost),
    ]);
    resources.host_vmm = false;
    let result = unsafe { resources.prepare_graphs(&files, &core, &phase) };
    assert!(
        result.is_ok(),
        "non-VMM destination copy replay failed: {}",
        result.err().map(|e| e.to_string()).unwrap_or_default()
    );
    let (calls, src_type, src_host, src_device, dst_type, dst_host, dst_device) = copy_endpoint_snapshot();
    assert_eq!(calls, 1);
    assert_eq!(src_type, driver::CU_MEMORYTYPE_DEVICE as i32);
    assert_eq!(src_host, 0);
    assert_eq!(src_device, 0x2000_0000);
    assert_eq!(
        dst_type,
        driver::CU_MEMORYTYPE_HOST as i32,
        "registered MappedHost copy destination must use CU_MEMORYTYPE_HOST"
    );
    assert_eq!(dst_host, 0x1000_0000);
    assert_eq!(dst_device, 0);

    // VMM-backed MappedHost destination uses device-addressable endpoints (DEVICE type).
    reset_copy_endpoint_snapshot();
    let mut resources = stub_resources(Arc::new(stub_driver()));
    resources.allocations = HashMap::from([
        copy_storage("dev_alloc", 0x2000_0000, Memory::Device),
        copy_storage("host_alloc", 0x1000_0000, Memory::MappedHost),
    ]);
    resources.host_vmm = true;
    let result = unsafe { resources.prepare_graphs(&files, &core, &phase) };
    assert!(
        result.is_ok(),
        "VMM destination copy replay failed: {}",
        result.err().map(|e| e.to_string()).unwrap_or_default()
    );
    let (calls, src_type, src_host, src_device, dst_type, dst_host, dst_device) = copy_endpoint_snapshot();
    assert_eq!(calls, 1);
    assert_eq!(src_type, driver::CU_MEMORYTYPE_DEVICE as i32);
    assert_eq!(src_host, 0);
    assert_eq!(src_device, 0x2000_0000);
    assert_eq!(dst_type, driver::CU_MEMORYTYPE_DEVICE as i32);
    assert_eq!(dst_host, 0);
    assert_eq!(dst_device, 0x1000_0000);
}

#[test]
fn t012d_copy_endpoint_maps_source_and_destination_memory_types_without_replay() {
    let storage = |address: u64, memory: Memory| Storage {
        base: address,
        address,
        nbytes: 4096,
        memory,
        fixed: memory != Memory::Device,
        mappings: Vec::new(),
    };
    let device = storage(0x2000_0000, Memory::Device);
    let host = storage(0x1000_0000, Memory::MappedHost);
    let peer = storage(0x3000_0000, Memory::Peer);

    let endpoint = copy_endpoint(&host, 64, 512, false);
    assert_eq!(endpoint.memory_type, driver::CU_MEMORYTYPE_HOST as i32);
    assert_eq!(endpoint.host as usize, 0x1000_0040);
    assert_eq!(endpoint.device, 0);
    assert_eq!(endpoint.pitch, 512);
    assert_eq!(endpoint.height, 1);

    let endpoint = copy_endpoint(&host, 64, 512, true);
    assert_eq!(endpoint.memory_type, driver::CU_MEMORYTYPE_DEVICE as i32);
    assert_eq!(endpoint.host as usize, 0);
    assert_eq!(endpoint.device, 0x1000_0040);

    let endpoint = copy_endpoint(&device, 64, 512, false);
    assert_eq!(endpoint.memory_type, driver::CU_MEMORYTYPE_DEVICE as i32);
    assert_eq!(endpoint.host as usize, 0);
    assert_eq!(endpoint.device, 0x2000_0040);

    let endpoint = copy_endpoint(&peer, 64, 512, false);
    assert_eq!(endpoint.memory_type, driver::CU_MEMORYTYPE_DEVICE as i32);
    assert_eq!(endpoint.host as usize, 0);
    assert_eq!(endpoint.device, 0x3000_0040);
}

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// T015: default all-zero preferred cluster dimension must not be sent on replay.
// ---------------------------------------------------------------------------

struct MemoryFiles(HashMap<String, Vec<u8>>);

impl payload::Files for MemoryFiles {
    fn span<'a>(&self, core: &'a Core, key: &str) -> Result<&'a protobuf::wire::Span> {
        core.resources
            .get(key)
            .ok_or_else(|| invalid(format!("missing resource {key}")))
    }
    fn source(&self, _span: &protobuf::wire::Span) -> Result<(&archive::PayloadFile, u64)> {
        unreachable!()
    }
    fn read(&self, _core: &Core, key: &str) -> Result<Vec<u8>> {
        self.0
            .get(key)
            .cloned()
            .ok_or_else(|| invalid(format!("missing resource {key}")))
    }
    fn records<'a>(&'a self, _core: &Core, key: &str) -> Result<payload::RecordReader<'a>> {
        let bytes = self
            .0
            .get(key)
            .ok_or_else(|| invalid(format!("missing resource {key}")))?;
        Ok(payload::RecordReader::Slice {
            bytes: bytes.clone(),
            position: 0,
        })
    }
    fn resource_reader<'a>(
        &'a self,
        _core: &Core,
        key: &str,
    ) -> Result<Box<dyn std::io::Read + 'a>> {
        let bytes = self
            .0
            .get(key)
            .ok_or_else(|| invalid(format!("missing resource {key}")))?;
        Ok(Box::new(std::io::Cursor::new(bytes.as_slice())))
    }
    fn path(&self) -> &std::path::Path {
        std::path::Path::new("campaign-memory-core")
    }
    fn source_index(&self, _span: &protobuf::wire::Span) -> Result<usize> {
        Ok(0)
    }
    fn asset_path(&self, _span: &protobuf::wire::Span) -> Result<std::path::PathBuf> {
        unreachable!()
    }
    fn release_page_cache(&self) {}
    fn retained_files(&self) -> Result<Vec<Arc<std::fs::File>>> {
        Ok(vec![])
    }
    fn direct_files(&self) -> Box<dyn Iterator<Item = Result<Arc<std::fs::File>>> + '_> {
        Box::new(std::iter::empty())
    }
    fn validate(&self, _core: &Core) -> Result<()> {
        Ok(())
    }
}

fn stub_resources(driver: Arc<Driver>) -> NativeResources {
    NativeResources {
        driver,
        context: 0x1000usize as Handle,
        primary_context: false,
        #[cfg(windows)]
        wddm_adapter: Default::default(),
        device: 0,
        rank: 0,
        peer_readers: HashMap::new(),
        allocations: HashMap::new(),
        modules: vec![],
        functions: HashMap::from([(0usize, 0x2000usize as Handle)]),
        templates: vec![],
        executables: vec![],
        names: vec![],
        peer_copy_graphs: vec![],
        peer_access_graphs: vec![],
        gate_peer_access: false,
        peer_table_allocations: HashSet::new(),
        peer_refs: Some((HashSet::new(), Vec::new())),
        peer_modules: HashSet::new(),
        reservations: vec![],
        execution: None,
        integrated: false,
        host_vmm: false,
        events: HashMap::new(),
        cache: None,
        host_mappings: Vec::new(),
        #[cfg(unix)]
        host_mmap_spans: Vec::new(),
        #[cfg(unix)]
        host_registrations: Vec::new(),
        resolved_graph_bounds: None,
        green_partition: None,
        persistent_worker: None,
        async_transfers: Vec::new(),
        applied_stack_limit: None,
        shared_cache_plan: None,
        vmm_sleep: None,
        kernel_stack: stack_limit::StackNeed::Empty,
    }
}

fn attribute_node_frame(attributes: Vec<protobuf::wire::Attribute>) -> Vec<u8> {
    let msg = protobuf::wire::Node {
        operation: Some(protobuf::wire::node::Operation::Kernel(
            protobuf::wire::Kernel {
                function: 0,
                grid: vec![1, 1, 1],
                block: vec![32, 1, 1],
                shared: 0,
                arguments: vec![],
                cooperative_grid_policy: 0,
                attributes,
            },
        )),
    }
    .encode_to_vec();
    let mut framed = Vec::with_capacity(4 + msg.len());
    framed.extend_from_slice(&(msg.len() as u32).to_le_bytes());
    framed.extend_from_slice(&msg);
    framed
}

fn single_graph_core(resource: &str) -> Core {
    Core {
        resources: HashMap::new(),
        architecture: [8, 9],
        allocations: vec![],
        modules: vec![],
        functions: vec![format::Function {
            id: 0,
            module: "m".into(),
            symbol: "k".into(),
            parameter_sizes: vec![],
            attributes: vec![],
        }],
        graphs: vec![format::Graph {
            name: "g".into(),
            flags: 0,
            resource: resource.into(),
            node_count: 1,
            edge_count: 0,
            functions: vec![0],
            min_compute_sms: 0,
            max_cluster_size: 0,
        }],
        reservations: vec![],
        execution: None,
        context: format::Context {
            flags: 0,
            cache: 0,
            limits: vec![],
        },
        events: vec![],
        external_extents: vec![],
        strided_initializers: vec![],
    }
}

fn wire_attribute(id: i32, data: Vec<u8>) -> protobuf::wire::Attribute {
    protobuf::wire::Attribute {
        id,
        value: Some(protobuf::wire::Blob {
            data,
            relocations: vec![],
        }),
    }
}

#[test]
fn t015_all_zero_preferred_cluster_attribute_is_not_replayed() {
    use driver::driver_campaign_stub::{
        graph_attribute_call_counts, reset_graph_attribute_call_counts, stub_driver,
    };

    // Zero attribute 11 (default preferred cluster dimension, no relocations) must be
    // skipped before cuGraphKernelNodeSetAttribute; the stub rejects attribute 11 as
    // stock R580 libcuda does.
    let attribute_ids = [1, 2, 4, 5, 8, 9, 10, 11, 14];
    let mixed_zero_attributes = attribute_ids
        .iter()
        .map(|&id| wire_attribute(id, vec![0; 64]))
        .collect::<Vec<_>>();
    let files = MemoryFiles(HashMap::from([(
        "g".into(),
        attribute_node_frame(mixed_zero_attributes),
    )]));
    let core = single_graph_core("g");
    let phase = crate::startup::StartupProgress::silent().phase("T015", Some(2));
    reset_graph_attribute_call_counts();
    let mut resources = stub_resources(Arc::new(stub_driver()));
    let result = unsafe { resources.prepare_graphs(&files, &core, &phase) };
    let (all_calls, preferred_calls) = graph_attribute_call_counts();
    assert_eq!(
        preferred_calls, 0,
        "all-zero attribute 11 must not reach cuGraphKernelNodeSetAttribute (all attribute calls={all_calls})"
    );
    assert_eq!(
        all_calls,
        attribute_ids.len() - 1,
        "all non-attribute-11 replay attributes must still reach CUDA"
    );
    assert!(
        result.is_ok(),
        "replay of recorded default attributes failed: {}",
        result.err().map(|e| e.to_string()).unwrap_or_default()
    );

    // Explicit 1x1x1 preferred cluster dimension must still reach CUDA and fail closed
    // when the driver rejects attribute 11.
    let mut explicit = vec![0u8; 64];
    explicit[0..4].copy_from_slice(&1u32.to_ne_bytes());
    explicit[4..8].copy_from_slice(&1u32.to_ne_bytes());
    explicit[8..12].copy_from_slice(&1u32.to_ne_bytes());
    let files = MemoryFiles(HashMap::from([(
        "g".into(),
        attribute_node_frame(vec![wire_attribute(11, explicit)]),
    )]));
    reset_graph_attribute_call_counts();
    let mut resources = stub_resources(Arc::new(stub_driver()));
    let result = unsafe { resources.prepare_graphs(&files, &core, &phase) };
    let (_, preferred_calls) = graph_attribute_call_counts();
    assert_eq!(
        preferred_calls, 1,
        "explicit preferred cluster preference must still reach CUDA"
    );
    assert!(
        result.is_err(),
        "explicit preferred cluster preference rejected by the driver must fail closed"
    );

    // Duplicate recorded attributes are rejected before replay by core validation.
    let duplicate_files = MemoryFiles(HashMap::from([(
        "g".into(),
        attribute_node_frame(vec![
            wire_attribute(11, vec![0; 64]),
            wire_attribute(11, vec![0; 64]),
        ]),
    )]));
    let mut resources = stub_resources(Arc::new(stub_driver()));
    let result = unsafe { resources.prepare_graphs(&duplicate_files, &core, &phase) };
    assert!(
        result.is_err(),
        "duplicate kernel-node attributes must be rejected"
    );
}
