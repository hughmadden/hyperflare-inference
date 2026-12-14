# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Resolve Linux sysfs PCIe root complexes and validate contiguous root groups.

Importing this module performs no CUDA/NVML driver import and reads no host
files. Root-complex resolution follows real Linux sysfs ancestry from a PCI
device leaf to its host bridge (``pciDDDD:BB``) without inferring topology from
GPU indices, UUIDs, or NUMA metadata.

Scope limitation: validating PCIe root-complex ancestry and contiguous group
partitions checks host-bridge placement only. Sharing or separating PCIe root
complexes does not establish CUDA peer-to-peer memory reachability, ACS state,
link health, or inter-root bandwidth; callers must verify CUDA peer access
separately.
"""

from collections.abc import Callable, Sequence
import os
from pathlib import Path
import re

DEFAULT_SYSFS_PCI_DEVICES_ROOT = Path("/sys/bus/pci/devices")

# Canonical 4-hex 16-bit PCI domain (dddd:bb:dd.f) or NVML zero-extended 8-hex
# domain (0000dddd:bb:dd.f); PCI device slots are 5-bit (00..1f) and functions
# are 3-bit (0..7).
_PCI_BUS_ID_RE = re.compile(
    r"(?P<domain>(?:0000)?[0-9a-fA-F]{4}):"
    r"(?P<bus>[0-9a-fA-F]{2}):"
    r"(?P<device>[01][0-9a-fA-F])\."
    r"(?P<function>[0-7])",
    re.ASCII,
)
_SYSFS_PCI_BDF_RE = re.compile(
    r"(?P<domain>[0-9a-f]{4}):(?P<bus>[0-9a-f]{2}):(?P<device>[01][0-9a-f])\.(?P<function>[0-7])",
    re.ASCII,
)
_SYSFS_ROOT_BRIDGE_RE = re.compile(
    r"pci(?P<domain>[0-9a-f]{4}):(?P<bus>[0-9a-f]{2})",
    re.ASCII,
)
_CANONICAL_ROOT_BRIDGE_RE = re.compile(
    r"pci(?P<domain>(?:0000)?[0-9a-fA-F]{4}):(?P<bus>[0-9a-fA-F]{2})",
    re.ASCII | re.IGNORECASE,
)
_ANY_PCI_BDF_RE = re.compile(
    r"[0-9a-fA-F]{4,8}:[0-9a-fA-F]{2}:[01][0-9a-fA-F]\.[0-7]",
    re.ASCII,
)
_ANY_ROOT_BRIDGE_RE = re.compile(
    r"pci[0-9a-fA-F]{4,8}:[0-9a-fA-F]{2}",
    re.ASCII | re.IGNORECASE,
)

__all__ = [
    "DEFAULT_SYSFS_PCI_DEVICES_ROOT",
    "normalize_pci_bus_id",
    "resolve_pcie_root_complex",
    "validate_contiguous_root_groups",
]


def normalize_pci_bus_id(pci_bus_id: str) -> str:
    """Validate and normalize a 4-hex or zero-extended NVML 8-hex PCI bus ID.

    Returns the canonical lowercase sysfs form ``dddd:bb:dd.f``. Non-string
    values, untrimmed whitespace, malformed fields, out-of-range PCI slot or
    function numbers, and 8-hex domains with non-zero upper 16 bits raise
    ``ValueError``.
    """
    if not isinstance(pci_bus_id, str):
        raise ValueError(f"PCI bus ID must be a string, got {type(pci_bus_id).__name__}")
    match = _PCI_BUS_ID_RE.fullmatch(pci_bus_id)
    if match is None:
        raise ValueError(
            f"invalid PCI bus ID {pci_bus_id!r}; expected canonical 4-hex (dddd:bb:dd.f) "
            "or zero-extended NVML 8-hex (0000dddd:bb:dd.f) format"
        )
    domain = match.group("domain")[-4:].lower()
    bus = match.group("bus").lower()
    device = match.group("device").lower()
    function = match.group("function")
    return f"{domain}:{bus}:{device}.{function}"


def _resolve_sysfs_devices_root(sysfs_root: Path) -> tuple[Path, Path]:
    """Resolve ``sysfs_root`` (``.../bus/pci/devices``) and its paired ``.../devices`` tree."""
    try:
        resolved_root = sysfs_root.resolve(strict=True)
        root_is_dir = resolved_root.is_dir()
    except (OSError, RuntimeError) as error:
        raise ValueError(f"cannot resolve sysfs_root {sysfs_root}: {error}") from error
    if not root_is_dir:
        raise ValueError(f"sysfs_root {sysfs_root} is not a directory")
    if resolved_root.parts[-3:] != ("bus", "pci", "devices"):
        raise ValueError(
            f"sysfs_root {sysfs_root} must resolve to a 'bus/pci/devices' directory"
        )
    sys_base = resolved_root.parents[2]
    devices_candidate = sys_base / "devices"
    try:
        devices_is_link = devices_candidate.is_symlink()
        devices_root = devices_candidate.resolve(strict=True)
        devices_is_dir = devices_root.is_dir()
    except (OSError, RuntimeError) as error:
        raise ValueError(
            f"cannot resolve paired sysfs devices root {devices_candidate} for {sysfs_root}: {error}"
        ) from error
    if devices_is_link or not devices_is_dir or devices_root != devices_candidate:
        raise ValueError(
            f"paired sysfs devices root {devices_candidate} must be a real directory inside {sys_base}"
        )
    return resolved_root, devices_root


def resolve_pcie_root_complex(
    pci_bus_id: str,
    *,
    sysfs_root: Path = DEFAULT_SYSFS_PCI_DEVICES_ROOT,
) -> str:
    """Resolve the PCIe host-bridge segment (``pciDDDD:BB``) for one PCI device.

    Follows the symbolic link ``sysfs_root / <canonical_bus_id>`` to its real
    sysfs device directory inside the paired ``devices`` tree, verifies that
    the resolved leaf matches the normalized PCI bus ID, walks intermediate PCI
    bridge ancestors in the same PCI domain to the enclosing ``pciDDDD:BB``
    host bridge, and rejects missing, escaped, mismatched, or ambiguous nested
    4- to 8-hex PCI/host-bridge ancestry within ``devices`` with ``ValueError``.
    """
    canonical_bus_id = normalize_pci_bus_id(pci_bus_id)
    if not isinstance(sysfs_root, (str, os.PathLike)):
        raise TypeError(f"sysfs_root must be path-like, got {type(sysfs_root).__name__}")
    if isinstance(sysfs_root, str) and not sysfs_root.strip():
        raise ValueError("sysfs_root must not be empty")
    resolved_root, devices_root = _resolve_sysfs_devices_root(Path(sysfs_root))
    entry = resolved_root / canonical_bus_id

    try:
        is_link = entry.is_symlink()
    except OSError as error:
        raise ValueError(
            f"cannot inspect sysfs PCI device link {entry} for {canonical_bus_id!r}: {error}"
        ) from error
    if not is_link:
        raise ValueError(
            f"sysfs PCI device entry {entry} for {canonical_bus_id!r} is missing or not a symbolic link"
        )

    try:
        resolved = entry.resolve(strict=True)
        is_dir = resolved.is_dir()
    except (OSError, RuntimeError) as error:
        raise ValueError(
            f"cannot resolve sysfs PCI device {canonical_bus_id!r} under {resolved_root}: {error}"
        ) from error
    if not is_dir:
        raise ValueError(
            f"resolved sysfs PCI device {resolved} for {canonical_bus_id!r} is not a directory"
        )
    if not resolved.is_relative_to(devices_root) or resolved == devices_root:
        raise ValueError(
            f"resolved sysfs PCI device {resolved} for {canonical_bus_id!r} "
            f"escapes sysfs devices root {devices_root}"
        )
    if resolved.name != canonical_bus_id:
        raise ValueError(
            f"resolved sysfs PCI leaf {resolved.name!r} does not match requested device {canonical_bus_id!r}"
        )

    leaf_domain = canonical_bus_id[:4]
    seen_bdfs = {canonical_bus_id}
    root_complex: str | None = None
    rel_parts = resolved.relative_to(devices_root).parts
    ancestors = iter(reversed(rel_parts[:-1]))

    for name in ancestors:
        root_match = _SYSFS_ROOT_BRIDGE_RE.fullmatch(name)
        if root_match is not None:
            if root_match.group("domain") != leaf_domain:
                raise ValueError(
                    f"PCIe root complex {name!r} domain does not match device {canonical_bus_id!r}"
                )
            root_complex = name
            break
        bridge_match = _SYSFS_PCI_BDF_RE.fullmatch(name)
        if bridge_match is not None:
            if bridge_match.group("domain") != leaf_domain:
                raise ValueError(
                    f"PCIe bridge ancestor {name!r} domain does not match device {canonical_bus_id!r}"
                )
            if name in seen_bdfs:
                raise ValueError(
                    f"duplicate PCI device {name!r} in sysfs ancestry for {canonical_bus_id!r}"
                )
            seen_bdfs.add(name)
            continue
        raise ValueError(
            f"cannot resolve PCIe root complex for {canonical_bus_id!r}: "
            f"unexpected non-PCI ancestor {name!r} in {resolved}"
        )

    if root_complex is None:
        raise ValueError(
            f"cannot resolve PCIe root complex for {canonical_bus_id!r}: "
            f"missing host-bridge ancestor in {resolved}"
        )

    for name in ancestors:
        if _ANY_ROOT_BRIDGE_RE.fullmatch(name) or _ANY_PCI_BDF_RE.fullmatch(name):
            raise ValueError(
                f"ambiguous PCIe sysfs ancestry for {canonical_bus_id!r}: "
                f"unexpected PCI ancestor {name!r} above {root_complex!r} in {resolved}"
            )

    return root_complex


def _normalize_root_identifier(root: object, bus_id: str) -> tuple[str, str]:
    """Validate and normalize a root-complex label returned by ``resolve_root``.

    Returns ``(display_root, comparison_key)``. Canonical 16-bit PCI host-bridge
    labels (``pciDDDD:BB`` or zero-extended ``pci0000DDDD:BB``, case-insensitive)
    normalize to lowercase ``pciDDDD:BB``. Malformed ``pci...:...`` labels fail
    closed. Non-PCI custom labels compare case-insensitively so case aliases
    cannot be counted as distinct roots.
    """
    if (
        not isinstance(root, str)
        or not root
        or root != root.strip()
        or any(ch.isspace() or ch == "\x00" for ch in root)
    ):
        raise ValueError(
            f"resolve_root returned invalid root complex identifier {root!r} for {bus_id!r}"
        )
    match = _CANONICAL_ROOT_BRIDGE_RE.fullmatch(root)
    if match is not None:
        canonical = f"pci{match.group('domain')[-4:].lower()}:{match.group('bus').lower()}"
        return canonical, canonical
    if root.lower().startswith("pci") and ":" in root:
        raise ValueError(
            f"resolve_root returned unsupported PCI root complex identifier {root!r} for {bus_id!r}; "
            "expected canonical 16-bit pciDDDD:BB format"
        )
    return root, root.casefold()


def validate_contiguous_root_groups(
    bus_ids: Sequence[str],
    *,
    group_sizes: Sequence[int],
    resolve_root: Callable[[str], str] = resolve_pcie_root_complex,
) -> tuple[str, ...]:
    """Validate that distinct PCI devices partition contiguously across distinct roots.

    Each entry in ``group_sizes`` must be an explicit positive ``int`` (not
    ``bool``). ``bus_ids`` must contain ``sum(group_sizes)`` valid PCI bus IDs
    that remain distinct after canonical normalization. Each contiguous slice
    defined by ``group_sizes`` must resolve to exactly one PCIe root complex,
    and every group must map to a root complex distinct from all other groups.

    Returns the ordered tuple of distinct root-complex identifiers, one per
    group in ``group_sizes``. Validating contiguous root groups checks host-
    bridge grouping only and does not prove CUDA peer-to-peer reachability.
    """
    if isinstance(group_sizes, (str, bytes, bytearray)) or not isinstance(group_sizes, Sequence):
        raise ValueError(
            f"group_sizes must be a non-empty sequence of positive integers, got {type(group_sizes).__name__}"
        )
    sizes = tuple(group_sizes)
    if not sizes:
        raise ValueError("group_sizes must be non-empty")
    for size in sizes:
        if type(size) is not int or size <= 0:
            raise ValueError(f"group_sizes entries must be positive integers, got {size!r}")

    if not callable(resolve_root):
        raise TypeError(f"resolve_root must be callable, got {type(resolve_root).__name__}")

    if isinstance(bus_ids, (str, bytes, bytearray)) or not isinstance(bus_ids, Sequence):
        raise ValueError(
            f"bus_ids must be a sequence of PCI bus ID strings, got {type(bus_ids).__name__}"
        )
    expected_count = sum(sizes)
    if len(bus_ids) != expected_count:
        raise ValueError(
            f"expected {expected_count} PCI bus IDs for group_sizes={sizes!r}, got {len(bus_ids)}"
        )

    seen_bus_ids: set[str] = set()
    canonical_bus_ids: list[str] = []
    for bus_id in bus_ids:
        canonical = normalize_pci_bus_id(bus_id)
        if canonical in seen_bus_ids:
            raise ValueError(f"duplicate PCI bus ID after normalization: {canonical!r}")
        seen_bus_ids.add(canonical)
        canonical_bus_ids.append(canonical)

    resolved_roots: list[tuple[str, str]] = []
    for canonical in canonical_bus_ids:
        resolved_roots.append(_normalize_root_identifier(resolve_root(canonical), canonical))

    group_roots: list[str] = []
    seen_root_keys: set[str] = set()
    offset = 0
    for group_index, size in enumerate(sizes):
        group_slice = resolved_roots[offset : offset + size]
        unique_keys = {key for _, key in group_slice}
        if len(unique_keys) != 1:
            raise ValueError(
                f"group {group_index} (indices {offset}..{offset + size - 1}) spans multiple "
                f"PCIe root complexes: {sorted({display for display, _ in group_slice})!r}"
            )
        unique_displays = {display for display, _ in group_slice}
        if len(unique_displays) != 1:
            raise ValueError(
                f"group {group_index} (indices {offset}..{offset + size - 1}) mixes case-aliased "
                f"root complex labels: {sorted(unique_displays)!r}"
            )
        group_root, group_key = group_slice[0]
        if group_key in seen_root_keys:
            raise ValueError(
                f"group {group_index} (indices {offset}..{offset + size - 1}) reuses "
                f"PCIe root complex {group_root!r} already assigned to another group"
            )
        seen_root_keys.add(group_key)
        group_roots.append(group_root)
        offset += size

    return tuple(group_roots)
