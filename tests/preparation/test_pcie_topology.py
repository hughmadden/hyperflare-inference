# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU-only behavioral tests for PCIe root-complex validation and optional NVML PCI bus IDs."""

from functools import partial
import importlib
import os
from pathlib import Path
import subprocess
import sys
import textwrap
import types

import pytest

from ignition import planning
from ignition.declaration import Checkpoint, RankCosts, Recipe, SamplingDefaults
from ignition.errors import CapacityError
from ignition.parameters import RecipeParameters

GIB = 1 << 30
MIB = 1 << 20


def _pcie_topology():
    return importlib.import_module("ignition.preparation.pcie_topology")


def _make_sysfs_device(
    tmp_path: Path,
    bus_id: str,
    *,
    root_complex: str | None,
    bridges: tuple[str, ...] = (),
    target_leaf: str | None = None,
    leaf_is_file: bool = False,
    extra_prefix: tuple[str, ...] = (),
) -> Path:
    """Create a synthetic sysfs PCI device tree with a relative symlink under ``sys/bus/pci/devices``."""
    sysfs_root = tmp_path / "sys" / "bus" / "pci" / "devices"
    sysfs_root.mkdir(parents=True, exist_ok=True)
    target = tmp_path / "sys" / "devices"
    for part in extra_prefix:
        target = target / part
    if root_complex is not None:
        target = target / root_complex
    for bridge in bridges:
        target = target / bridge
    leaf = target / (bus_id if target_leaf is None else target_leaf)
    if leaf_is_file:
        leaf.parent.mkdir(parents=True, exist_ok=True)
        leaf.write_text("", encoding="utf-8")
    else:
        leaf.mkdir(parents=True, exist_ok=True)
    link = sysfs_root / bus_id
    link.symlink_to(os.path.relpath(leaf, sysfs_root))
    return sysfs_root


def _install_fake_cuda(monkeypatch, fake_nvml, fake_driver=None):
    cuda_pkg = types.ModuleType("cuda")
    cuda_pkg.__path__ = []
    bindings_pkg = types.ModuleType("cuda.bindings")
    bindings_pkg.__path__ = []
    cuda_pkg.bindings = bindings_pkg
    bindings_pkg.nvml = fake_nvml
    monkeypatch.setitem(sys.modules, "cuda", cuda_pkg)
    monkeypatch.setitem(sys.modules, "cuda.bindings", bindings_pkg)
    monkeypatch.setitem(sys.modules, "cuda.bindings.nvml", fake_nvml)
    if fake_driver is not None:
        bindings_pkg.driver = fake_driver
        monkeypatch.setitem(sys.modules, "cuda.bindings.driver", fake_driver)


def _uuid_bytes(text: str) -> bytes:
    cleaned = text[4:] if text.lower().startswith("gpu-") else text
    return bytes.fromhex(cleaned.replace("-", ""))


def _make_fake_driver(cuda_devices, *, include_uuid=True, include_count=True, calls=None):
    """Build an instrumented fake ``cuda.bindings.driver`` module without touching real CUDA."""
    log = [] if calls is None else calls
    by_handle = {dev["handle"]: dev for dev in cuda_devices}
    active_ctx = []

    def cu_init(flags):
        log.append("driver_init")
        return (0,)

    def by_bus(bus_bytes):
        log.append(("by_bus", bus_bytes))
        for dev in cuda_devices:
            if dev.get("bus_id") is not None and dev["bus_id"].lower() == bus_bytes.lower():
                return (0, dev["handle"])
        return (1, 0)

    def device_get_count():
        log.append("device_get_count")
        return (0, len(cuda_devices))

    def device_get(ordinal):
        log.append(("device_get", ordinal))
        if 0 <= ordinal < len(cuda_devices):
            return (0, cuda_devices[ordinal]["handle"])
        return (101, 0)

    def device_get_uuid_v2(handle):
        log.append(("device_get_uuid", handle))
        dev = by_handle.get(handle)
        if dev is None or dev.get("uuid") is None:
            return (1, None)
        raw = dev["uuid"]
        if isinstance(raw, str):
            raw = _uuid_bytes(raw)
        return (0, types.SimpleNamespace(bytes=raw))

    def device_get_attribute(attr, handle):
        assert attr == 18
        dev = by_handle.get(handle)
        if dev is None:
            return (101, 0)
        return (0, 1 if dev["integrated"] else 0)

    def device_total_mem(handle):
        dev = by_handle.get(handle)
        if dev is None:
            return (101, 0)
        return (0, dev["total"])

    def retain_ctx(handle):
        log.append(("retain", handle))
        return (0, handle + 1000)

    def push_ctx(ctx):
        log.append(("push", ctx))
        active_ctx.append(ctx - 1000)
        return (0,)

    def pop_ctx():
        log.append("pop")
        handle = active_ctx.pop()
        return (0, handle + 1000)

    def release_ctx(handle):
        log.append(("release", handle))
        return (0,)

    def mem_get_info():
        dev = by_handle[active_ctx[-1]]
        return (0, dev["free"], dev["total"])

    ns = types.SimpleNamespace(
        CUresult=types.SimpleNamespace(CUDA_SUCCESS=0),
        CUdevice_attribute=types.SimpleNamespace(CU_DEVICE_ATTRIBUTE_INTEGRATED=18),
        cuInit=cu_init,
        cuDeviceGetByPCIBusId=by_bus,
        cuDeviceGet=device_get,
        cuDeviceGetAttribute=device_get_attribute,
        cuDeviceTotalMem=device_total_mem,
        cuDevicePrimaryCtxRetain=retain_ctx,
        cuCtxPushCurrent=push_ctx,
        cuCtxPopCurrent=pop_ctx,
        cuDevicePrimaryCtxRelease=release_ctx,
        cuMemGetInfo=mem_get_info,
    )
    if include_count:
        ns.cuDeviceGetCount = device_get_count
    if include_uuid:
        ns.cuDeviceGetUuid_v2 = device_get_uuid_v2
    return ns, log


def _toy_recipe() -> Recipe:
    checkpoint = Checkpoint(
        alias="toy-alias",
        repository="example/toy",
        revision="ab12cd34" + "0" * 32,
        architecture="ToyForCausalLM",
        stored_bytes=16 * GIB,
        device_bytes=16 * GIB,
    )
    return Recipe(
        name="toy",
        served_model_name="toy",
        checkpoints=(checkpoint,),
        context=32768,
        page_tokens=64,
        parameters=RecipeParameters(max_concurrency=4, prefill_chunk=4096),
        ranks=types.MappingProxyType({1: RankCosts(10 * MIB, 1 * MIB, 1 * GIB)}),
        plain_ranks=types.MappingProxyType({}),
        prepare=lambda *args, **kwargs: None,
        usage=lambda prepared: (),
        sampling_defaults=SamplingDefaults(temperature=1.0, top_p=1.0, top_k=-1),
    )


def test_import_performs_no_driver_import_or_sysfs_inspection():
    repo_root = Path(__file__).resolve().parents[2]
    probe = textwrap.dedent(
        """
        import builtins
        import importlib
        import inspect
        import io
        import os
        from pathlib import Path
        import sys

        repo_root = sys.argv[1]
        sys.path[:] = [repo_root, *(entry for entry in sys.path if entry != repo_root)]

        driver_modules = ("cuda.bindings", "cuda.bindings.nvml", "cuda.bindings.driver")
        for name in driver_modules:
            if name in sys.modules:
                raise AssertionError(f"driver module already loaded before import test: {name}")

        forbidden_prefixes = ("cuda", "pynvml")
        blocked_imports = []

        class _BlockDriverImports:
            def find_spec(self, fullname, path=None, target=None):
                if any(fullname == prefix or fullname.startswith(prefix + ".") for prefix in forbidden_prefixes):
                    blocked_imports.append(fullname)
                    raise AssertionError(f"unexpected driver import during module import: {fullname}")
                return None

        sys.meta_path.insert(0, _BlockDriverImports())

        sysfs_hits = []

        def _check_sysfs(op, path):
            if isinstance(path, (str, bytes, os.PathLike)):
                decoded = os.fsdecode(path)
                if decoded == "/sys" or decoded.startswith("/sys/"):
                    sysfs_hits.append((op, decoded))
                    raise AssertionError(f"unexpected /sys inspection via {op} during import: {decoded!r}")

        def _guard_path_arg(op, real_fn, kw_name="path"):
            def wrapped(*args, **kwargs):
                if args:
                    _check_sysfs(op, args[0])
                elif kw_name in kwargs:
                    _check_sysfs(op, kwargs[kw_name])
                return real_fn(*args, **kwargs)
            return wrapped

        def _audit_hook(event, args):
            if event in ("open", "os.listdir", "os.scandir") and args:
                _check_sysfs(f"audit:{event}", args[0])

        os.stat = _guard_path_arg("os.stat", os.stat)
        os.lstat = _guard_path_arg("os.lstat", os.lstat)
        os.scandir = _guard_path_arg("os.scandir", os.scandir)
        os.listdir = _guard_path_arg("os.listdir", os.listdir)
        os.readlink = _guard_path_arg("os.readlink", os.readlink)
        os.open = _guard_path_arg("os.open", os.open)
        io.open = _guard_path_arg("io.open", io.open, kw_name="file")
        builtins.open = _guard_path_arg("builtins.open", builtins.open, kw_name="file")
        sys.addaudithook(_audit_hook)

        pcie = importlib.import_module("ignition.preparation.pcie_topology")
        planning_mod = importlib.import_module("ignition.planning")

        if blocked_imports:
            raise AssertionError(f"blocked driver imports occurred: {blocked_imports!r}")
        if sysfs_hits:
            raise AssertionError(f"blocked /sys accesses occurred: {sysfs_hits!r}")
        for name in driver_modules:
            if name in sys.modules:
                raise AssertionError(f"driver module present in sys.modules after import: {name}")

        default_root = inspect.signature(pcie.resolve_pcie_root_complex).parameters["sysfs_root"].default
        if default_root != Path("/sys/bus/pci/devices"):
            raise AssertionError(f"unexpected default sysfs_root: {default_root!r}")

        gpu = planning_mod.Gpu(0, "Card", "GPU-0", 1, 1, (12, 0))
        if gpu.pci_bus_id is not None:
            raise AssertionError(f"expected default Gpu.pci_bus_id=None, got {gpu.pci_bus_id!r}")

        print("IMPORT_GUARD_OK")
        """
    )
    result = subprocess.run(
        [sys.executable, "-B", "-c", probe, str(repo_root)],
        cwd=str(repo_root),
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 0 and result.stdout.strip() == "IMPORT_GUARD_OK", (
        f"isolated import check failed (returncode={result.returncode})\n"
        f"stdout:\n{result.stdout}\n"
        f"stderr:\n{result.stderr}"
    )


def test_normalize_pci_bus_id_canonical_4_and_nvml_8_hex_domains():
    pcie = _pcie_topology()

    assert pcie.normalize_pci_bus_id("0000:01:00.0") == "0000:01:00.0"
    assert pcie.normalize_pci_bus_id("0000:1A:1F.7") == "0000:1a:1f.7"
    assert pcie.normalize_pci_bus_id("ABCD:ef:10.3") == "abcd:ef:10.3"
    assert pcie.normalize_pci_bus_id("00000000:01:00.0") == "0000:01:00.0"
    assert pcie.normalize_pci_bus_id("00000001:8A:00.0") == "0001:8a:00.0"
    assert pcie.normalize_pci_bus_id("0000FFFF:ff:1f.7") == "ffff:ff:1f.7"
    assert pcie.normalize_pci_bus_id(pcie.normalize_pci_bus_id("00000001:8A:00.0")) == "0001:8a:00.0"

    invalid = (
        None,
        0,
        True,
        b"0000:01:00.0",
        "",
        "   ",
        " 0000:01:00.0",
        "0000:01:00.0 ",
        "0000:01:00.0\n",
        "00010000:01:00.0",
        "abcd1234:01:00.0",
        "000:01:00.0",
        "00000:01:00.0",
        "000000:01:00.0",
        "000000000:01:00.0",
        "0000:1:00.0",
        "0000:01:0.0",
        "0000:01:20.0",
        "0000:01:ff.0",
        "0000:01:00.8",
        "0000:01:00.a",
        "0000-01-00.0",
        "../0000:01:00.0",
        "0000:01:00.0/sub",
    )
    for bad in invalid:
        with pytest.raises(ValueError):
            pcie.normalize_pci_bus_id(bad)


def test_resolve_pcie_root_complex_follows_real_sysfs_ancestry(tmp_path):
    pcie = _pcie_topology()

    # Direct child of a host bridge on the root bus.
    sysfs_root = _make_sysfs_device(tmp_path, "0000:00:02.0", root_complex="pci0000:00")
    assert pcie.resolve_pcie_root_complex("0000:00:02.0", sysfs_root=sysfs_root) == "pci0000:00"

    # Single root port queried via both canonical 4-hex and NVML 8-hex bus IDs.
    _make_sysfs_device(
        tmp_path,
        "0000:1a:00.0",
        root_complex="pci0000:16",
        bridges=("0000:16:02.0",),
    )
    assert pcie.resolve_pcie_root_complex("0000:1a:00.0", sysfs_root=sysfs_root) == "pci0000:16"
    assert pcie.resolve_pcie_root_complex("00000000:1A:00.0", sysfs_root=sysfs_root) == "pci0000:16"

    # Multi-hop PCIe switch ancestry.
    _make_sysfs_device(
        tmp_path,
        "0000:85:00.0",
        root_complex="pci0000:80",
        bridges=("0000:80:03.1", "0000:81:00.0", "0000:82:08.0"),
    )
    assert pcie.resolve_pcie_root_complex("0000:85:00.0", sysfs_root=sysfs_root) == "pci0000:80"

    # Non-zero PCI segment with platform ancestor directories above the host bridge.
    _make_sysfs_device(
        tmp_path,
        "0005:01:00.0",
        root_complex="pci0005:00",
        bridges=("0005:00:00.0",),
        extra_prefix=("platform", "141a0000.pcie"),
    )
    assert pcie.resolve_pcie_root_complex("00000005:01:00.0", sysfs_root=sysfs_root) == "pci0005:00"

    # Chained symlink resolving to a matching PCI leaf directory.
    chain_target = tmp_path / "sys" / "devices" / "pci0000:40" / "0000:40:01.0" / "0000:41:00.0"
    chain_target.mkdir(parents=True)
    hop = tmp_path / "hop_link"
    hop.symlink_to(chain_target)
    (sysfs_root / "0000:41:00.0").symlink_to(hop)
    assert pcie.resolve_pcie_root_complex("0000:41:00.0", sysfs_root=sysfs_root) == "pci0000:40"

    # Enclosing directories outside the synthetic sys tree named like a PCI BDF or host bridge
    # must not trigger false ambiguity because the upward scan stops at sys/devices.
    outer_bdf_root = _make_sysfs_device(
        tmp_path / "0000:01:00.0",
        "0000:01:00.0",
        root_complex="pci0000:00",
        bridges=("0000:00:01.0",),
    )
    assert pcie.resolve_pcie_root_complex("0000:01:00.0", sysfs_root=outer_bdf_root) == "pci0000:00"

    outer_bridge_root = _make_sysfs_device(
        tmp_path / "pci0000:99",
        "0000:01:00.0",
        root_complex="pci0000:00",
        bridges=("0000:00:01.0",),
    )
    assert pcie.resolve_pcie_root_complex("0000:01:00.0", sysfs_root=outer_bridge_root) == "pci0000:00"


def test_resolve_pcie_root_complex_rejects_missing_mismatched_and_spoofed_sysfs(tmp_path):
    pcie = _pcie_topology()
    sysfs_root = tmp_path / "sys" / "bus" / "pci" / "devices"
    sysfs_root.mkdir(parents=True)

    # Missing device symlink or missing sysfs root fails closed with no index/NUMA fallback.
    with pytest.raises(ValueError):
        pcie.resolve_pcie_root_complex("0000:01:00.0", sysfs_root=sysfs_root)
    with pytest.raises(ValueError):
        pcie.resolve_pcie_root_complex("0000:01:00.0", sysfs_root=tmp_path / "absent")

    # Dangling symlink.
    (sysfs_root / "0000:02:00.0").symlink_to(tmp_path / "sys" / "devices" / "pci0000:00" / "0000:02:00.0")
    with pytest.raises(ValueError):
        pcie.resolve_pcie_root_complex("0000:02:00.0", sysfs_root=sysfs_root)

    # Symlink loop.
    loop_a = sysfs_root / "0000:03:00.0"
    loop_b = tmp_path / "loop_b"
    loop_a.symlink_to(loop_b)
    loop_b.symlink_to(loop_a)
    with pytest.raises(ValueError):
        pcie.resolve_pcie_root_complex("0000:03:00.0", sysfs_root=sysfs_root)

    # Leaf resolves to a regular file rather than a PCI device directory.
    _make_sysfs_device(tmp_path, "0000:04:00.0", root_complex="pci0000:00", leaf_is_file=True)
    with pytest.raises(ValueError):
        pcie.resolve_pcie_root_complex("0000:04:00.0", sysfs_root=sysfs_root)

    # Plain directory directly under a fake host-bridge directory passed as sysfs_root (not a symlink).
    spoof_root = tmp_path / "pci0000:00"
    (spoof_root / "0000:05:00.0").mkdir(parents=True)
    with pytest.raises(ValueError):
        pcie.resolve_pcie_root_complex("0000:05:00.0", sysfs_root=spoof_root)

    # Symlink points to a different PCI device leaf.
    _make_sysfs_device(
        tmp_path,
        "0000:06:00.0",
        root_complex="pci0000:00",
        bridges=("0000:00:01.0",),
        target_leaf="0000:07:00.0",
    )
    with pytest.raises(ValueError):
        pcie.resolve_pcie_root_complex("0000:06:00.0", sysfs_root=sysfs_root)

    # Symlink points directly to the host bridge instead of a PCI device leaf.
    bridge_only = tmp_path / "sys" / "devices" / "pci0000:10"
    bridge_only.mkdir(parents=True)
    (sysfs_root / "0000:08:00.0").symlink_to(bridge_only)
    with pytest.raises(ValueError):
        pcie.resolve_pcie_root_complex("0000:08:00.0", sysfs_root=sysfs_root)

    # Symlink points to wrong-case leaf directory.
    _make_sysfs_device(
        tmp_path,
        "0000:0a:00.0",
        root_complex="pci0000:00",
        bridges=("0000:00:01.0",),
        target_leaf="0000:0A:00.0",
    )
    with pytest.raises(ValueError):
        pcie.resolve_pcie_root_complex("0000:0a:00.0", sysfs_root=sysfs_root)

    # Missing host bridge ancestor.
    _make_sysfs_device(
        tmp_path,
        "0000:0b:00.0",
        root_complex=None,
        bridges=("0000:00:01.0",),
    )
    with pytest.raises(ValueError):
        pcie.resolve_pcie_root_complex("0000:0b:00.0", sysfs_root=sysfs_root)

    # Non-PCI intermediate directory between leaf and host bridge.
    _make_sysfs_device(
        tmp_path,
        "0000:0c:00.0",
        root_complex="pci0000:00",
        bridges=("spoof_dir",),
    )
    with pytest.raises(ValueError):
        pcie.resolve_pcie_root_complex("0000:0c:00.0", sysfs_root=sysfs_root)

    # Domain mismatch on host bridge or intermediate PCI bridge.
    _make_sysfs_device(
        tmp_path,
        "0000:0d:00.0",
        root_complex="pci0001:00",
        bridges=("0000:00:01.0",),
    )
    with pytest.raises(ValueError):
        pcie.resolve_pcie_root_complex("0000:0d:00.0", sysfs_root=sysfs_root)

    _make_sysfs_device(
        tmp_path,
        "0000:0e:00.0",
        root_complex="pci0000:00",
        bridges=("0001:00:01.0",),
    )
    with pytest.raises(ValueError):
        pcie.resolve_pcie_root_complex("0000:0e:00.0", sysfs_root=sysfs_root)

    # Duplicate PCI BDF in ancestry.
    _make_sysfs_device(
        tmp_path,
        "0000:0f:00.0",
        root_complex="pci0000:00",
        bridges=("0000:0f:00.0",),
    )
    with pytest.raises(ValueError):
        pcie.resolve_pcie_root_complex("0000:0f:00.0", sysfs_root=sysfs_root)

    # Spoofed ambiguity: nested host bridges directly, under a bridge, or separated by a wrapper.
    _make_sysfs_device(
        tmp_path,
        "0000:11:00.0",
        root_complex="pci0000:80",
        bridges=("0000:80:01.0",),
        extra_prefix=("pci0000:00",),
    )
    with pytest.raises(ValueError):
        pcie.resolve_pcie_root_complex("0000:11:00.0", sysfs_root=sysfs_root)

    _make_sysfs_device(
        tmp_path,
        "0000:12:00.0",
        root_complex="pci0000:80",
        bridges=("0000:80:01.0",),
        extra_prefix=("pci0000:00", "0000:00:01.0"),
    )
    with pytest.raises(ValueError):
        pcie.resolve_pcie_root_complex("0000:12:00.0", sysfs_root=sysfs_root)

    _make_sysfs_device(
        tmp_path,
        "0000:13:00.0",
        root_complex="pci0000:80",
        bridges=("0000:80:01.0",),
        extra_prefix=("pci0000:99", "wrapper"),
    )
    with pytest.raises(ValueError):
        pcie.resolve_pcie_root_complex("0000:13:00.0", sysfs_root=sysfs_root)

    # Spoofed ambiguity: PCI bridge BDF sitting above the host bridge.
    _make_sysfs_device(
        tmp_path,
        "0000:14:00.0",
        root_complex="pci0000:80",
        bridges=("0000:80:01.0",),
        extra_prefix=("0000:00:0e.0",),
    )
    with pytest.raises(ValueError):
        pcie.resolve_pcie_root_complex("0000:14:00.0", sysfs_root=sysfs_root)

    # Uppercase host bridge name is not valid Linux sysfs naming.
    _make_sysfs_device(
        tmp_path,
        "0000:15:00.0",
        root_complex="PCI0000:00",
        bridges=("0000:00:01.0",),
    )
    with pytest.raises(ValueError):
        pcie.resolve_pcie_root_complex("0000:15:00.0", sysfs_root=sysfs_root)

    # Containment: symlink escaping outside the paired sys/devices tree is rejected.
    escaped_target = tmp_path / "outside" / "pci0000:80" / "0000:80:01.0" / "0000:81:00.0"
    escaped_target.mkdir(parents=True)
    (sysfs_root / "0000:81:00.0").symlink_to(escaped_target)
    with pytest.raises(ValueError):
        pcie.resolve_pcie_root_complex("0000:81:00.0", sysfs_root=sysfs_root)

    # Containment: sysfs_root not ending in bus/pci/devices or with a symlinked devices root escaping sys/.
    non_sysfs_root = tmp_path / "custom_devices"
    non_sysfs_root.mkdir()
    (non_sysfs_root / "0000:82:00.0").symlink_to(escaped_target.parent / "0000:82:00.0")
    (escaped_target.parent / "0000:82:00.0").mkdir()
    with pytest.raises(ValueError):
        pcie.resolve_pcie_root_complex("0000:82:00.0", sysfs_root=non_sysfs_root)

    escape_sys = tmp_path / "escape_sys"
    escape_pci = escape_sys / "bus" / "pci" / "devices"
    escape_pci.mkdir(parents=True)
    external_devices = tmp_path / "external_devices"
    ext_leaf = external_devices / "pci0000:80" / "0000:80:01.0" / "0000:83:00.0"
    ext_leaf.mkdir(parents=True)
    (escape_sys / "devices").symlink_to(external_devices)
    (escape_pci / "0000:83:00.0").symlink_to(ext_leaf)
    with pytest.raises(ValueError):
        pcie.resolve_pcie_root_complex("0000:83:00.0", sysfs_root=escape_pci)

    # Nested 5- to 8-hex domain PCI/host-bridge ambiguity inside sys/devices is rejected.
    for bdf, prefix in (
        ("0000:85:00.0", ("pci10000:00", "10000:00:01.0")),
        ("0000:86:00.0", ("pci10000:00",)),
        ("0000:87:00.0", ("pci00010000:00",)),
        ("0000:88:00.0", ("abcd1234:01:00.0",)),
    ):
        _make_sysfs_device(
            tmp_path,
            bdf,
            root_complex="pci0000:80",
            bridges=("0000:80:01.0",),
            extra_prefix=prefix,
        )
        with pytest.raises(ValueError):
            pcie.resolve_pcie_root_complex(bdf, sysfs_root=sysfs_root)


def test_validate_contiguous_root_groups_accepts_polarities_and_triangular_groups(tmp_path):
    pcie = _pcie_topology()

    group_a = ("0000:01:00.0", "0000:02:00.0", "0000:03:00.0", "0000:04:00.0")
    group_b = ("0000:81:00.0", "0000:82:00.0", "0000:83:00.0", "0000:84:00.0")
    group_c = ("0000:c1:00.0", "0000:c2:00.0", "0000:c3:00.0")

    sysfs_root = tmp_path / "sys" / "bus" / "pci" / "devices"
    for bdf in group_a:
        sysfs_root = _make_sysfs_device(tmp_path, bdf, root_complex="pci0000:00", bridges=("0000:00:01.0",))
    for bdf in group_b:
        _make_sysfs_device(tmp_path, bdf, root_complex="pci0000:80", bridges=("0000:80:01.0",))
    for bdf in group_c:
        _make_sysfs_device(tmp_path, bdf, root_complex="pci0000:c0", bridges=("0000:c0:01.0",))

    resolver = partial(pcie.resolve_pcie_root_complex, sysfs_root=sysfs_root)

    # Mix canonical 4-hex and NVML 8-hex uppercase inputs in both polarities.
    mixed_a = ("00000000:01:00.0", "0000:02:00.0", "00000000:03:00.0", "0000:04:00.0")
    mixed_b = ("0000:81:00.0", "00000000:82:00.0", "0000:83:00.0", "00000000:84:00.0")
    assert pcie.validate_contiguous_root_groups(
        (*mixed_a, *mixed_b), group_sizes=(4, 4), resolve_root=resolver
    ) == ("pci0000:00", "pci0000:80")
    assert pcie.validate_contiguous_root_groups(
        (*mixed_b, *mixed_a), group_sizes=(4, 4), resolve_root=resolver
    ) == ("pci0000:80", "pci0000:00")

    # Asymmetric triangular partition (1, 2, 3) across three distinct roots.
    triangular = (group_a[0], *group_b[:2], *group_c)
    assert pcie.validate_contiguous_root_groups(
        triangular, group_sizes=(1, 2, 3), resolve_root=resolver
    ) == ("pci0000:00", "pci0000:80", "pci0000:c0")

    # Single contiguous root group.
    assert pcie.validate_contiguous_root_groups(
        group_a[:2], group_sizes=(2,), resolve_root=resolver
    ) == ("pci0000:00",)


def test_validate_contiguous_root_groups_rejects_bad_sizes_duplicates_and_bad_groupings(tmp_path):
    pcie = _pcie_topology()

    group_a = ("0000:01:00.0", "0000:02:00.0", "0000:03:00.0", "0000:04:00.0", "0000:05:00.0")
    group_b = ("0000:81:00.0", "0000:82:00.0", "0000:83:00.0", "0000:84:00.0", "0000:85:00.0")
    group_c = ("0000:c1:00.0", "0000:c2:00.0", "0000:c3:00.0")

    sysfs_root = tmp_path / "sys" / "bus" / "pci" / "devices"
    for bdf in group_a:
        sysfs_root = _make_sysfs_device(tmp_path, bdf, root_complex="pci0000:00", bridges=("0000:00:01.0",))
    for bdf in group_b:
        _make_sysfs_device(tmp_path, bdf, root_complex="pci0000:80", bridges=("0000:80:01.0",))
    for bdf in group_c:
        _make_sysfs_device(tmp_path, bdf, root_complex="pci0000:c0", bridges=("0000:c0:01.0",))

    resolver = partial(pcie.resolve_pcie_root_complex, sysfs_root=sysfs_root)

    # Explicit positive integers only: bool, zero, negative, float, str, empty, and non-sequence are rejected.
    for bad_sizes, sample in (
        ((True, True), (group_a[0], group_b[0])),
        ((False,), ()),
        ((1, True), (group_a[0], group_b[0])),
        ((0, 2), group_a[:2]),
        ((-1, 3), group_a[:2]),
        ((1.0, 1), (group_a[0], group_b[0])),
        (("1", "1"), (group_a[0], group_b[0])),
        ((), ()),
        ("11", (group_a[0], group_b[0])),
        (None, (group_a[0],)),
    ):
        with pytest.raises(ValueError):
            pcie.validate_contiguous_root_groups(sample, group_sizes=bad_sizes, resolve_root=resolver)

    # Bare string or non-sequence bus_ids are rejected.
    with pytest.raises(ValueError):
        pcie.validate_contiguous_root_groups("0000:01:00.0", group_sizes=(12,), resolve_root=resolver)
    with pytest.raises(ValueError):
        pcie.validate_contiguous_root_groups(None, group_sizes=(1,), resolve_root=resolver)

    # Missing/None bus IDs fail closed without bypass.
    with pytest.raises(ValueError):
        pcie.validate_contiguous_root_groups((group_a[0], None), group_sizes=(2,), resolve_root=resolver)

    # Count mismatch.
    with pytest.raises(ValueError):
        pcie.validate_contiguous_root_groups((*group_a[:4], *group_b[:3]), group_sizes=(4, 4), resolve_root=resolver)

    # Exact and normalized (4-hex vs NVML 8-hex / mixed-case) duplicate bus IDs are rejected.
    with pytest.raises(ValueError):
        pcie.validate_contiguous_root_groups((group_a[0], group_a[0]), group_sizes=(2,), resolve_root=resolver)
    with pytest.raises(ValueError):
        pcie.validate_contiguous_root_groups(
            ("0000:01:00.0", "00000000:01:00.0"), group_sizes=(2,), resolve_root=resolver
        )
    with pytest.raises(ValueError):
        pcie.validate_contiguous_root_groups(
            ("0000:c1:00.0", "00000000:C1:00.0"), group_sizes=(2,), resolve_root=resolver
        )

    # Symmetric 4+4 wrong splits, interleaved orders, single root, and 3-root splits.
    bad_4x4 = (
        (*group_a[:3], *group_b[:5]),                                              # unbalanced 3+5
        (*group_a[:3], *group_b[:4], group_a[3]),                                  # wraparound
        (group_a[0], group_b[0], group_a[1], group_b[1],
         group_a[2], group_b[2], group_a[3], group_b[3]),                          # interleaved 1x1
        (*group_a[:2], *group_b[:2], *group_a[2:4], *group_b[2:4]),                # interleaved 2x2
        (*group_a[:4], *group_b[:2], *group_c[:2]),                                # 3 roots
    )
    for order in bad_4x4:
        with pytest.raises(ValueError):
            pcie.validate_contiguous_root_groups(order, group_sizes=(4, 4), resolve_root=resolver)

    # Single root shared across two groups.
    with pytest.raises(ValueError):
        pcie.validate_contiguous_root_groups(group_a[:4], group_sizes=(2, 2), resolve_root=resolver)

    # Triangular wrong slice boundaries, interleaved, and reused non-adjacent sibling root.
    for bad_tri in (
        (*group_a[:2], group_b[0], *group_c),                                      # 2+1+3 != 1+2+3
        (group_a[0], *group_b[:3], *group_c[:2]),                                  # 1+3+2 != 1+2+3
        (group_a[0], group_b[0], group_c[0], group_b[1], *group_c[1:]),            # interleaved
        (group_a[0], *group_b[:2], *group_a[1:4]),                                 # reused non-adjacent sibling root A
    ):
        with pytest.raises(ValueError):
            pcie.validate_contiguous_root_groups(bad_tri, group_sizes=(1, 2, 3), resolve_root=resolver)

    # Reused non-adjacent sibling root on symmetric (2, 2, 2): [A, A, B, B, A, A].
    with pytest.raises(ValueError):
        pcie.validate_contiguous_root_groups(
            (*group_a[:2], *group_b[:2], *group_a[2:4]), group_sizes=(2, 2, 2), resolve_root=resolver
        )

    # Missing sysfs entry fails closed.
    with pytest.raises(ValueError):
        pcie.validate_contiguous_root_groups(
            (group_a[0], "0000:fe:00.0"), group_sizes=(1, 1), resolve_root=resolver
        )

    # Resolver returning empty/None/whitespace or non-callable resolver fails closed.
    for bad_root in (None, "", "   ", " pci0000:00", 0):
        with pytest.raises(ValueError):
            pcie.validate_contiguous_root_groups(
                (group_a[0],), group_sizes=(1,), resolve_root=lambda _bdf, r=bad_root: r
            )
    with pytest.raises(TypeError):
        pcie.validate_contiguous_root_groups((group_a[0],), group_sizes=(1,), resolve_root=None)

    # Case-aliased or zero-extended spellings of the same root must not count as distinct groups.
    for root_0, root_1 in (
        ("pci0000:aa", "pci0000:AA"),
        ("pci0000:0a", "pci0000:0A"),
        ("PCI0000:aa", "pci0000:aa"),
        ("pci00000000:aa", "pci0000:aa"),
        ("rootA", "roota"),
    ):
        mapping = {
            **{bdf: root_0 for bdf in group_a[:4]},
            **{bdf: root_1 for bdf in group_b[:4]},
        }
        with pytest.raises(ValueError):
            pcie.validate_contiguous_root_groups(
                (*group_a[:4], *group_b[:4]), group_sizes=(4, 4), resolve_root=mapping.__getitem__
            )

    # Malformed or wide-domain PCI root labels from a custom resolver are rejected.
    with pytest.raises(ValueError):
        pcie.validate_contiguous_root_groups(
            (group_a[0], group_b[0]),
            group_sizes=(1, 1),
            resolve_root={group_a[0]: "pci10000:00", group_b[0]: "pci0000:80"}.__getitem__,
        )

    # Distinct canonical PCI roots returned in uppercase normalize cleanly to lowercase.
    assert pcie.validate_contiguous_root_groups(
        (group_a[0], group_b[0]),
        group_sizes=(1, 1),
        resolve_root={group_a[0]: "PCI0000:0A", group_b[0]: "pci0000:8B"}.__getitem__,
    ) == ("pci0000:0a", "pci0000:8b")


def test_gpu_preserves_construction_identity_and_default_plan_serialization():
    base = planning.Gpu(0, "Card", "GPU-0000", 48 * GIB, 46 * GIB, (12, 0))
    assert base.integrated is False
    assert base.pci_bus_id is None

    integrated = planning.Gpu(2, "SoC", "GPU-0002", 8 * GIB, 7 * GIB, (8, 7), integrated=True)
    assert integrated.integrated is True
    assert integrated.pci_bus_id is None

    with_bus = planning.Gpu(0, "Card", "GPU-0000", 48 * GIB, 46 * GIB, (12, 0), pci_bus_id="0000:1a:00.0")
    with_nvml_bus = planning.Gpu(0, "Card", "GPU-0000", 48 * GIB, 46 * GIB, (12, 0), pci_bus_id="00000000:1A:00.0")
    assert with_bus.pci_bus_id == "0000:1a:00.0"
    assert with_nvml_bus == with_bus
    assert with_nvml_bus.pci_bus_id == "0000:1a:00.0"
    assert base == planning.Gpu(0, "Card", "GPU-0000", 48 * GIB, 46 * GIB, (12, 0))
    assert hash(base) == hash(planning.Gpu(0, "Card", "GPU-0000", 48 * GIB, 46 * GIB, (12, 0)))
    assert with_bus != base

    # Unknown optional PCI metadata does not break Gpu construction or ordinary non-topology planning,
    # while explicit topology validation still fails closed.
    unknown_bus = planning.Gpu(0, "Card", "GPU-0000", 48 * GIB, 46 * GIB, (12, 0), pci_bus_id="unknown-pci")
    wide_bus = planning.Gpu(0, "Card", "GPU-0000", 48 * GIB, 46 * GIB, (12, 0), pci_bus_id="10000:01:00.0")
    assert unknown_bus.pci_bus_id == "unknown-pci"
    assert wide_bus.pci_bus_id == "10000:01:00.0"
    pcie = _pcie_topology()
    for unvalidated in (unknown_bus.pci_bus_id, wide_bus.pci_bus_id):
        with pytest.raises(ValueError):
            pcie.validate_contiguous_root_groups((unvalidated,), group_sizes=(1,))

    # restrict_gpus preserves GPU identity matching (index/UUID) and carries pci_bus_id through renumbering.
    second_with_bus = planning.Gpu(1, "Card", "GPU-0001", 48 * GIB, 46 * GIB, (12, 0), pci_bus_id="0000:81:00.0")
    restricted = planning.restrict_gpus((with_bus, second_with_bus, integrated), "GPU-0001,0,2")
    assert [gpu.index for gpu in restricted] == [0, 1, 2]
    assert [gpu.uuid for gpu in restricted] == ["GPU-0001", "GPU-0000", "GPU-0002"]
    assert [gpu.pci_bus_id for gpu in restricted] == ["0000:81:00.0", "0000:1a:00.0", None]

    # Default Plan.to_dict() serialization preserves its existing GPU key set.
    recipe = _toy_recipe()
    for gpu in (base, with_bus, unknown_bus, wide_bus):
        planned = planning.plan(recipe, recipe.checkpoints[0], (gpu,), selected=(0,))
        serialized_gpus = planned.to_dict()["gpus"]
        assert serialized_gpus == [
            {
                "index": gpu.index,
                "name": gpu.name,
                "uuid": gpu.uuid,
                "free_bytes": gpu.free_bytes,
                "total_bytes": gpu.total_bytes,
            }
        ]


def test_discover_gpus_propagates_nvml_pci_bus_id_and_falls_back_to_none(monkeypatch):
    pcie = _pcie_topology()

    class FakeNVMLError(Exception):
        pass

    class FakeNotSupportedError(FakeNVMLError):
        pass

    def make_nvml(device_specs, state, *, include_pci=True):
        class FakeNVML:
            NVMLError = FakeNVMLError
            NotSupportedError = FakeNotSupportedError

            @staticmethod
            def init_v2():
                pass

            @staticmethod
            def shutdown():
                state["shutdowns"] += 1

            @staticmethod
            def device_get_count_v2():
                return len(device_specs)

            @staticmethod
            def device_get_handle_by_index_v2(index):
                return index

            @staticmethod
            def device_get_cuda_compute_capability(handle):
                cap = device_specs[handle]["cap"]
                if isinstance(cap, BaseException):
                    raise cap
                return cap

            @staticmethod
            def device_get_memory_info_v2(handle):
                mem = device_specs[handle]["mem"]
                if isinstance(mem, BaseException):
                    raise mem
                return types.SimpleNamespace(total=mem[0], free=mem[1])

            @staticmethod
            def device_get_name(handle):
                return device_specs[handle]["name"]

            @staticmethod
            def device_get_uuid(handle):
                return device_specs[handle]["uuid"]

        if include_pci:
            @staticmethod
            def device_get_pci_info_v3(handle):
                bus_id = device_specs[handle]["bus_id"]
                if isinstance(bus_id, BaseException):
                    raise bus_id
                return types.SimpleNamespace(bus_id=bus_id)

            FakeNVML.device_get_pci_info_v3 = device_get_pci_info_v3
        return FakeNVML

    state = {"shutdowns": 0}
    forbidden_driver = types.SimpleNamespace(
        cuInit=lambda _flags: (_ for _ in ()).throw(AssertionError("POSIX discrete discovery must not initialize CUDA")),
    )

    # 1. Ordinary POSIX discrete NVML-only discovery never initializes CUDA driver.
    discrete_specs = [
        {"cap": (12, 0), "mem": (48 * GIB, 46 * GIB), "name": "GPU-A", "uuid": "GPU-00000000-0000-0000-0000-000000000000", "bus_id": "00000000:1A:00.0"},
        {"cap": (12, 0), "mem": (48 * GIB, 45 * GIB), "name": "GPU-B", "uuid": "GPU-00000000-0000-0000-0000-000000000001", "bus_id": b"00000001:8B:00.0\x00\x00"},
        {"cap": FakeNotSupportedError("npu"), "mem": None, "name": "NPU", "uuid": "NPU-0", "bus_id": AssertionError("must not query")},
        {"cap": (12, 0), "mem": (48 * GIB, 44 * GIB), "name": "GPU-C", "uuid": "GPU-00000000-0000-0000-0000-000000000003", "bus_id": FakeNotSupportedError("no pci")},
        {"cap": (12, 0), "mem": (48 * GIB, 43 * GIB), "name": "GPU-D", "uuid": "GPU-00000000-0000-0000-0000-000000000004", "bus_id": "   "},
        {"cap": (12, 0), "mem": (48 * GIB, 42 * GIB), "name": "GPU-E", "uuid": "GPU-00000000-0000-0000-0000-000000000005", "bus_id": "N/A"},
    ]
    _install_fake_cuda(monkeypatch, make_nvml(discrete_specs, state), forbidden_driver)
    monkeypatch.setattr(planning, "os", types.SimpleNamespace(name="posix"))

    discovered = planning.discover_gpus()
    assert state["shutdowns"] == 1
    assert [(g.index, g.integrated, g.pci_bus_id) for g in discovered] == [
        (0, False, "0000:1a:00.0"),
        (1, False, "0001:8b:00.0"),
        (3, False, None),
        (4, False, None),
        (5, False, None),
    ]

    # Missing optional pci_bus_id from NVML cannot silently bypass explicit topology validation.
    with pytest.raises(ValueError):
        pcie.validate_contiguous_root_groups(
            [discovered[0].pci_bus_id, discovered[2].pci_bus_id],
            group_sizes=(1, 1),
            resolve_root=lambda _bdf: "pci0000:00",
        )

    # Minimal NVML binding lacking device_get_pci_info_v3 falls back cleanly to pci_bus_id=None without CUDA.
    minimal_specs = [
        {"cap": (12, 0), "mem": (24 * GIB, 22 * GIB), "name": "GPU-Minimal", "uuid": "GPU-MIN-0"},
    ]
    _install_fake_cuda(monkeypatch, make_nvml(minimal_specs, state, include_pci=False), forbidden_driver)
    minimal = planning.discover_gpus()
    assert state["shutdowns"] == 2
    assert len(minimal) == 1 and minimal[0].pci_bus_id is None

    # 2. POSIX integrated GPU with invalid "N/A" PCI bus ID never passes "N/A" to cuDeviceGetByPCIBusId.
    igpu_uuid = "GPU-22222222-2222-2222-2222-222222222222"
    monkeypatch.setattr(
        planning.Path,
        "read_text",
        lambda path: f"MemAvailable: {100 * (GIB // 1024)} kB\n",
    )
    posix_na_specs = [
        {"cap": (12, 1), "mem": FakeNotSupportedError("integrated"), "name": "IGPU", "uuid": igpu_uuid, "bus_id": "N/A"},
    ]
    driver, calls = _make_fake_driver(
        [{"handle": 11, "bus_id": None, "uuid": igpu_uuid, "integrated": 1, "total": 121 * GIB, "free": 100 * GIB}],
        include_uuid=False,
    )
    _install_fake_cuda(monkeypatch, make_nvml(posix_na_specs, state), driver)
    posix_na_gpu, = planning.discover_gpus()
    assert (posix_na_gpu.total_bytes, posix_na_gpu.free_bytes, posix_na_gpu.integrated, posix_na_gpu.pci_bus_id) == (
        121 * GIB, 100 * GIB, True, None
    )
    assert not any(entry[0] == "by_bus" for entry in calls if isinstance(entry, tuple))
    assert ("device_get", 0) in calls

    # Single CUDA GPU at NVML index 1 (after a non-CUDA NPU at index 0) uses CUDA ordinal 0, not 1.
    npu_plus_igpu = [
        {"cap": FakeNotSupportedError("npu"), "mem": None, "name": "NPU", "uuid": "NPU-0", "bus_id": "N/A"},
        {"cap": (8, 7), "mem": FakeNotSupportedError("integrated"), "name": "Orin", "uuid": igpu_uuid, "bus_id": FakeNotSupportedError("no pci")},
    ]
    driver, calls = _make_fake_driver(
        [{"handle": 12, "bus_id": None, "uuid": igpu_uuid, "integrated": 1, "total": 16 * GIB, "free": 14 * GIB}],
        include_uuid=False,
    )
    _install_fake_cuda(monkeypatch, make_nvml(npu_plus_igpu, state), driver)
    shifted_gpu, = planning.discover_gpus()
    assert (shifted_gpu.index, shifted_gpu.total_bytes, shifted_gpu.free_bytes, shifted_gpu.integrated, shifted_gpu.pci_bus_id) == (
        1, 16 * GIB, 16 * GIB, True, None
    )
    assert ("device_get", 0) in calls and ("device_get", 1) not in calls

    # 3. Windows single iGPU carveout with missing PCI or "N/A" resolves shared budget via instrumented driver.
    monkeypatch.setattr(planning, "os", types.SimpleNamespace(name="nt"))
    for raw_bus in (FakeNotSupportedError("no pci"), "N/A"):
        win_igpu_specs = [
            {"cap": (12, 0), "mem": (2 * GIB, 1 * GIB), "name": "Win-IGPU", "uuid": igpu_uuid, "bus_id": raw_bus},
        ]
        driver, calls = _make_fake_driver(
            [{"handle": 7, "bus_id": None, "uuid": igpu_uuid, "integrated": 1, "total": 110 * GIB, "free": 105 * GIB}],
            include_uuid=False,
        )
        _install_fake_cuda(monkeypatch, make_nvml(win_igpu_specs, state), driver)
        win_gpu, = planning.discover_gpus()
        assert (win_gpu.total_bytes, win_gpu.free_bytes, win_gpu.integrated, win_gpu.pci_bus_id) == (
            110 * GIB, 105 * GIB, True, None
        )
        assert not any(entry[0] == "by_bus" for entry in calls if isinstance(entry, tuple))
        assert ("retain", 7) in calls and ("release", 7) in calls

    # Windows single discrete GPU with "N/A" never passes "N/A" to CUDA and keeps NVML VRAM without context creation.
    disc_uuid = "GPU-11111111-1111-1111-1111-111111111111"
    win_disc_specs = [
        {"cap": (12, 0), "mem": (24 * GIB, 22 * GIB), "name": "Win-Discrete", "uuid": disc_uuid, "bus_id": "N/A"},
    ]
    driver, calls = _make_fake_driver(
        [{"handle": 5, "bus_id": None, "uuid": disc_uuid, "integrated": 0, "total": 24 * GIB, "free": 22 * GIB}],
        include_uuid=False,
    )
    _install_fake_cuda(monkeypatch, make_nvml(win_disc_specs, state), driver)
    win_disc, = planning.discover_gpus()
    assert (win_disc.total_bytes, win_disc.free_bytes, win_disc.integrated, win_disc.pci_bus_id) == (
        24 * GIB, 22 * GIB, False, None
    )
    assert not any(entry[0] == "by_bus" for entry in calls if isinstance(entry, tuple))
    assert not any(entry[0] == "retain" for entry in calls if isinstance(entry, tuple))

    # 4. Multi-GPU reversed ordinals (NVML 0 = iGPU without PCI, NVML 1 = discrete with PCI;
    #    CUDA ordinal 0 = discrete, CUDA ordinal 1 = iGPU):
    #    - With CUDA UUID support, resolves the right card on both Windows and POSIX.
    #    - Without CUDA UUID support (or unmatched UUID), fails closed instead of reading the wrong card.
    reversed_cuda = [
        {"handle": 20, "bus_id": b"00000000:01:00.0", "uuid": disc_uuid, "integrated": 0, "total": 24 * GIB, "free": 22 * GIB},
        {"handle": 21, "bus_id": None, "uuid": igpu_uuid, "integrated": 1, "total": 110 * GIB, "free": 105 * GIB},
    ]
    for os_name, igpu_mem in (("nt", (2 * GIB, 1 * GIB)), ("posix", FakeNotSupportedError("integrated"))):
        monkeypatch.setattr(planning, "os", types.SimpleNamespace(name=os_name))
        multi_specs = [
            {"cap": (12, 0), "mem": igpu_mem, "name": "Multi-IGPU", "uuid": igpu_uuid, "bus_id": "N/A"},
            {"cap": (12, 0), "mem": (24 * GIB, 22 * GIB), "name": "Multi-Discrete", "uuid": disc_uuid, "bus_id": "00000000:01:00.0"},
        ]

        # Healthy safe-identity path via CUDA UUID matching.
        driver, calls = _make_fake_driver(reversed_cuda, include_uuid=True)
        _install_fake_cuda(monkeypatch, make_nvml(multi_specs, state), driver)
        gpus = planning.discover_gpus()
        expected_free = 105 * GIB if os_name == "nt" else 100 * GIB
        assert [(g.index, g.uuid, g.total_bytes, g.free_bytes, g.integrated, g.pci_bus_id) for g in gpus] == [
            (0, igpu_uuid, 110 * GIB, expected_free, True, None),
            (1, disc_uuid, 24 * GIB, 22 * GIB, False, "0000:01:00.0"),
        ]
        assert not any(entry == ("by_bus", b"N/A") for entry in calls)

        # Unverifiable ordinal path (no CUDA UUID API) fails closed instead of probing CUDA ordinal 0 as NVML 0.
        driver_no_uuid, _ = _make_fake_driver(reversed_cuda, include_uuid=False)
        _install_fake_cuda(monkeypatch, make_nvml(multi_specs, state), driver_no_uuid)
        with pytest.raises(CapacityError):
            planning.discover_gpus()

        # Unmatched UUID in CUDA also fails closed instead of falling back to NVML index.
        other_cuda = [
            {"handle": 20, "bus_id": b"00000000:01:00.0", "uuid": disc_uuid, "integrated": 0, "total": 24 * GIB, "free": 22 * GIB},
            {"handle": 22, "bus_id": None, "uuid": "GPU-33333333-3333-3333-3333-333333333333", "integrated": 1, "total": 64 * GIB, "free": 60 * GIB},
        ]
        driver_mismatch, _ = _make_fake_driver(other_cuda, include_uuid=True)
        _install_fake_cuda(monkeypatch, make_nvml(multi_specs, state), driver_mismatch)
        with pytest.raises(CapacityError):
            planning.discover_gpus()
