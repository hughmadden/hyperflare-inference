# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Join tensor-parallel ranks on separate hosts through rank zero's rendezvous.

Each host starts its own rank process. Rank zero listens on an address every
peer can reach, such as a DGX Spark's RoCE fabric address. A peer knocks on
that rendezvous with its rank, the world size, its source identity, and its
host topology. Rank zero admits every rank once and serves authenticated
checkpoint metadata and exact routed byte ranges while each peer prepares its
own shard. Ranks form a Gloo group through a TCP store on rank zero, which
collectives use to exchange their RDMA endpoints.

Every peer holds two TCP connections to rank zero. The control connection
carries the handshake, the preparation assignment, memory reports and the serve
command, and stays open for the group's lifetime: losing it ends the process on
the other side, because a rank cannot complete collectives without its peers.
The executor connection carries Helios's per-step coordination, or rank zero's
steps under Ignition's diagnostic direct execution (`ignition debug-serve --direct`).
"""

import contextlib
import fcntl
import hashlib
import hmac
import io
import ipaddress
import json
import os
import pickle
import secrets
import select
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import types
from dataclasses import MISSING, dataclass, fields, is_dataclass, replace
from datetime import timedelta
from pathlib import Path
from typing import Union, get_args, get_origin, get_type_hints

from .source_identity import is_prepared_object_module, source_identity

PROTOCOL = 7
MAX_WORLD = 16
# Peers wait here while rank zero compiles the complete serving catalog.
_PREPARATION_TIMEOUT = timedelta(hours=2)
_HANDSHAKE_SECONDS = 30
_HANDSHAKE_BYTES = 65536
_MAX_MESSAGE = 64 << 20
_MAX_HEADER = 65536
_SHUTDOWN_SECONDS = 120
_JSON, _STRUCT = b"J", b"S"

_SAFE_BUILTINS = frozenset({
    "bool", "bytearray", "bytes", "complex", "dict", "float", "frozenset",
    "int", "list", "object", "range", "set", "slice", "str", "tuple",
})
_SAFE_STDLIB_SYMBOLS = {
    "builtins": _SAFE_BUILTINS,
    "collections": frozenset({"OrderedDict", "defaultdict"}),
    "copyreg": frozenset({"_reconstructor"}),
    "datetime": frozenset({"timedelta"}),
    "decimal": frozenset({"Decimal"}),
    "fractions": frozenset({"Fraction"}),
    "pathlib": frozenset({"Path", "PosixPath", "PurePosixPath", "PureWindowsPath", "WindowsPath"}),
    "pathlib._local": frozenset({"Path", "PosixPath", "PurePosixPath", "PureWindowsPath", "WindowsPath"}),
    "types": frozenset({"SimpleNamespace"}),
}


def _canonical_json(value) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _loads_json(data):
    try:
        return json.loads(data)
    except RecursionError as error:
        raise ValueError("malformed JSON nesting depth") from error


def _apply_deadline(sock, deadline: float | None) -> None:
    if deadline is None:
        return
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError("rank rendezvous handshake timed out")
    sock.settimeout(max(0.001, remaining))


def _send(sock, kind, payload, *, deadline=None):
    _apply_deadline(sock, deadline)
    sock.sendall(kind + struct.pack("<Q", len(payload)) + payload)


def _receive_exact(sock, count, *, deadline=None):
    data = bytearray()
    while len(data) < count:
        _apply_deadline(sock, deadline)
        chunk = sock.recv(min(count - len(data), 1 << 20))
        if not chunk:
            raise ConnectionError("rank rendezvous connection closed")
        data += chunk
    return bytes(data)


def _receive(sock, kind, *, limit=_MAX_MESSAGE, deadline=None):
    header = _receive_exact(sock, 9, deadline=deadline)
    size = struct.unpack("<Q", header[1:])[0]
    if header[:1] != kind or size > limit:
        raise ConnectionError("unexpected rank rendezvous message")
    return _receive_exact(sock, size, deadline=deadline)


def _send_raw_json(sock, value, *, deadline=None):
    payload = _canonical_json(value)
    if len(payload) > _HANDSHAKE_BYTES:
        raise ValueError("handshake message exceeds bounded capacity")
    _send(sock, _JSON, payload, deadline=deadline)


def _receive_raw_json(sock, *, deadline=None):
    return _loads_json(_receive(sock, _JSON, limit=_HANDSHAKE_BYTES, deadline=deadline))


def _topology_digest(topology) -> str:
    return hashlib.sha256(_canonical_json(topology)).hexdigest()


def _handshake_context(
    *,
    protocol,
    channel,
    rank,
    world,
    identity,
    server_nonce,
    peer_nonce,
    topology_sha256: str | None = None,
    session: str | None = None,
) -> bytes:
    payload = {
        "protocol": protocol,
        "channel": channel,
        "rank": rank,
        "world": world,
        "identity": identity,
        "server_nonce": server_nonce,
        "peer_nonce": peer_nonce,
    }
    if channel == "control":
        if not isinstance(topology_sha256, str) or not topology_sha256:
            raise ValueError("control handshake requires topology digest")
        payload["topology_sha256"] = topology_sha256
    elif channel == "executor":
        if not isinstance(session, str) or not session:
            raise ValueError("executor handshake requires session identifier")
        payload["session"] = session
    else:
        raise ValueError(f"unsupported handshake channel {channel!r}")
    return _canonical_json(payload)


def _handshake_proof(key: bytes, role: bytes, **binding) -> str:
    return hmac.digest(key, role + _handshake_context(**binding), "sha256").hex()


def _handshake_session_key(key: bytes, **binding) -> bytes:
    return hmac.digest(key, b"rendezvous-session" + _handshake_context(**binding), "sha256")


class AuthChannel:
    """Authenticate each rendezvous frame, its direction role, and its monotonic sequence."""

    def __init__(self, sock: socket.socket, key: bytes, *, server: bool):
        self.sock = sock
        self.key = key
        self.send_role, self.receive_role = (b"root", b"peer") if server else (b"peer", b"root")
        self.sent = 0
        self.received = 0
        self._send_lock = threading.Lock()
        self._recv_lock = threading.Lock()

    def fileno(self) -> int:
        return self.sock.fileno()

    def getsockname(self):
        return self.sock.getsockname()

    def getpeername(self):
        return self.sock.getpeername()

    def settimeout(self, timeout):
        return self.sock.settimeout(timeout)

    def setsockopt(self, *args, **kwargs):
        return self.sock.setsockopt(*args, **kwargs)

    def shutdown(self, how: int):
        return self.sock.shutdown(how)

    def close(self):
        return self.sock.close()

    def send_frame(self, kind: str, payload: bytes = b"") -> None:
        if len(payload) > _MAX_MESSAGE:
            raise ValueError("authenticated rendezvous payload exceeds bounded capacity")
        with self._send_lock:
            header = _canonical_json({
                "kind": kind,
                "sequence": self.sent,
                "bytes": len(payload),
            })
            if len(header) > _MAX_HEADER:
                raise ValueError("authenticated rendezvous header exceeds bounded capacity")
            signature = hmac.digest(
                self.key,
                self.send_role + struct.pack("<I", len(header)) + header + payload,
                "sha256",
            )
            self.sock.sendall(struct.pack("<I", len(header)) + header + payload + signature)
            self.sent += 1

    def receive_frame(self, expected: str | None = None) -> tuple[str, bytes]:
        with self._recv_lock:
            header_len, = struct.unpack("<I", _receive_exact(self.sock, 4))
            if header_len > _MAX_HEADER:
                raise ValueError("authenticated rendezvous header exceeds bounded capacity")
            header = _receive_exact(self.sock, header_len)
            message = _loads_json(header)
            if not isinstance(message, dict):
                raise ValueError("authenticated rendezvous header must be a JSON object")
            length = message.get("bytes")
            if type(length) is not int or not 0 <= length <= _MAX_MESSAGE:
                raise ValueError("invalid authenticated rendezvous payload length")
            payload = _receive_exact(self.sock, length)
            signature = _receive_exact(self.sock, 32)
            actual = hmac.digest(
                self.key,
                self.receive_role + struct.pack("<I", len(header)) + header + payload,
                "sha256",
            )
            if not hmac.compare_digest(signature, actual):
                raise ValueError("rendezvous message authentication failed")
            seq = message.get("sequence")
            if type(seq) is not int or seq != self.received:
                raise ValueError("rendezvous message sequence differs")
            kind = message.get("kind")
            if not isinstance(kind, str):
                raise ValueError("invalid rendezvous message kind")
            if expected is not None and kind != expected:
                raise ValueError(f"expected rendezvous {expected!r}, received {kind!r}")
            self.received += 1
            return kind, payload

    def send_json(self, value) -> None:
        self.send_frame("json", json.dumps(value, sort_keys=True).encode("utf-8"))

    def receive_json(self):
        _, payload = self.receive_frame("json")
        return _loads_json(payload)


def send_json(target, value):
    if isinstance(target, AuthChannel):
        target.send_json(value)
        return
    _send(target, _JSON, json.dumps(value, sort_keys=True).encode("utf-8"))


def receive_json(target):
    if isinstance(target, AuthChannel):
        return target.receive_json()
    return _loads_json(_receive(target, _JSON))


class _RestrictedAssignmentUnpickler(pickle.Unpickler):
    """Restrict pickled assignment globals to safe containers, paths, dtypes, and bound recipe modules."""

    def find_class(self, module, name):
        if not isinstance(module, str) or not isinstance(name, str):
            raise pickle.UnpicklingError("invalid pickle global")
        allowed = _SAFE_STDLIB_SYMBOLS.get(module)
        if allowed is not None:
            if name not in allowed:
                raise pickle.UnpicklingError(f"blocked pickle global {module}.{name}")
            return super().find_class(module, name)
        if module == "torch":
            if not name.isidentifier() or name.startswith("_"):
                raise pickle.UnpicklingError(f"blocked pickle global {module}.{name}")
            obj = super().find_class(module, name)
            import torch

            if not isinstance(obj, torch.dtype):
                raise pickle.UnpicklingError(f"blocked pickle global {module}.{name}")
            return obj
        if module == "ignition.cli" or module.startswith("ignition.cli."):
            raise pickle.UnpicklingError(f"blocked pickle cli module {module}.{name}")
        if not is_prepared_object_module(module):
            raise pickle.UnpicklingError(f"blocked pickle module {module}.{name}")
        if any(not part.isidentifier() or part.startswith("__") for part in name.split(".")):
            raise pickle.UnpicklingError(f"blocked pickle symbol {module}.{name}")
        obj = super().find_class(module, name)
        if isinstance(obj, types.ModuleType):
            raise pickle.UnpicklingError(f"blocked pickle module reference {module}.{name}")
        obj_module = getattr(obj, "__module__", None)
        if (
            not isinstance(obj_module, str)
            or obj_module == "ignition.cli"
            or obj_module.startswith("ignition.cli.")
            or not is_prepared_object_module(obj_module)
        ):
            raise pickle.UnpicklingError(f"blocked re-exported pickle global {module}.{name}")
        return obj


def _loads_restricted_assignment(payload: bytes):
    return _RestrictedAssignmentUnpickler(io.BytesIO(payload)).load()


def send_assignment(channel, value) -> None:
    if not isinstance(channel, AuthChannel):
        raise RuntimeError("preparation assignment requires an authenticated control channel")
    channel.send_frame("assignment", pickle.dumps(value))


def receive_assignment(channel):
    if not isinstance(channel, AuthChannel):
        raise RuntimeError("preparation assignment requires an authenticated control channel")
    _, payload = channel.receive_frame("assignment")
    return _loads_restricted_assignment(payload)


def _encode_structured(value) -> bytes:
    if value is None:
        header = _canonical_json({"none": True})
        return struct.pack("<I", len(header)) + header
    if not isinstance(value, dict):
        raise TypeError("structured executor message must be a dict or None")
    chunks: list[bytes] = []
    header_obj = {"value": dict(value)}
    uploads_target = None
    uploads = None
    if "uploads" in value:
        uploads_target = "root"
        uploads = value["uploads"]
        header_obj["value"]["uploads"] = None
    elif isinstance(value.get("step"), dict) and "uploads" in value["step"]:
        uploads_target = "step"
        step_copy = dict(value["step"])
        uploads = step_copy["uploads"]
        step_copy["uploads"] = None
        header_obj["value"]["step"] = step_copy
    if uploads_target is not None:
        meta = []
        for buf, off, data in uploads:
            raw = bytes(data) if not isinstance(data, bytes) else data
            meta.append([str(buf), int(off), len(raw)])
            chunks.append(raw)
        header_obj["uploads_target"] = uploads_target
        header_obj["uploads_meta"] = meta
        header_obj["uploads_tuple"] = isinstance(uploads, tuple)
    header = _canonical_json(header_obj)
    if len(header) > _MAX_HEADER:
        raise ValueError("structured executor header exceeds bounded capacity")
    return b"".join((struct.pack("<I", len(header)), header, *chunks))


def _decode_structured(raw: bytes):
    if len(raw) < 4:
        raise ValueError("truncated structured executor message")
    header_len, = struct.unpack("<I", raw[:4])
    if header_len > _MAX_HEADER or 4 + header_len > len(raw):
        raise ValueError("invalid structured executor header length")
    header = _loads_json(raw[4:4 + header_len])
    if not isinstance(header, dict):
        raise ValueError("structured executor header must be a JSON object")
    blob = memoryview(raw)[4 + header_len:]
    if header.get("none"):
        if len(blob) != 0:
            raise ValueError("stop message cannot carry upload bytes")
        return None
    value = header.get("value")
    if not isinstance(value, dict):
        raise ValueError("structured executor payload must be a JSON object")
    if "uploads_meta" in header:
        target = header.get("uploads_target")
        meta = header["uploads_meta"]
        if target not in ("root", "step") or not isinstance(meta, list):
            raise ValueError("invalid structured upload metadata")
        uploads = []
        cursor = 0
        for entry in meta:
            if not isinstance(entry, list) or len(entry) != 3:
                raise ValueError("invalid structured upload descriptor")
            buf, off, size = entry
            if (
                not isinstance(buf, str)
                or type(off) is not int
                or type(size) is not int
                or size < 0
                or cursor + size > len(blob)
            ):
                raise ValueError("invalid structured upload bounds")
            uploads.append((buf, off, bytes(blob[cursor:cursor + size])))
            cursor += size
        if cursor != len(blob):
            raise ValueError("structured upload payload size differs from descriptors")
        restored = tuple(uploads) if header.get("uploads_tuple") else uploads
        if target == "root":
            value["uploads"] = restored
        else:
            if not isinstance(value.get("step"), dict):
                raise ValueError("missing step object for structured uploads")
            value["step"]["uploads"] = restored
    elif len(blob) != 0:
        raise ValueError("unexpected binary payload without upload metadata")
    return value


def send_structured(target, value) -> None:
    payload = _encode_structured(value)
    if isinstance(target, AuthChannel):
        target.send_frame("struct", payload)
        return
    _send(target, _STRUCT, payload)


def receive_structured(target):
    if isinstance(target, AuthChannel):
        _, raw = target.receive_frame("struct")
    else:
        raw = _receive(target, _STRUCT)
    return _decode_structured(raw)


def _hint_contains(hint, target_type) -> bool:
    if hint is target_type:
        return True
    origin = get_origin(hint)
    if origin is types.UnionType or origin is Union:
        return any(_hint_contains(arg, target_type) for arg in get_args(hint))
    return origin is target_type


def _encode_export_options(options) -> dict | None:
    from .core_snapshot import ExportOptions

    if options is None:
        return None
    if not isinstance(options, ExportOptions):
        raise TypeError(f"expected ExportOptions or None; got {type(options).__name__}")
    encoded = {}
    for item in fields(ExportOptions):
        value = getattr(options, item.name)
        encoded[item.name] = str(value) if isinstance(value, Path) else value
    return encoded


def _decode_export_options(data):
    from .core_snapshot import ExportOptions

    if data is None:
        return None
    if not isinstance(data, dict):
        raise ValueError("export options must be a JSON object")
    option_fields = fields(ExportOptions)
    allowed = {item.name for item in option_fields}
    unknown = sorted(set(data) - allowed)
    if unknown:
        raise ValueError(f"unexpected export options fields: {', '.join(unknown)}")
    hints = get_type_hints(ExportOptions)
    kwargs = {}
    for item in option_fields:
        if item.name not in data:
            if item.default is not MISSING or item.default_factory is not MISSING:
                continue
            raise ValueError(f"missing required export option {item.name!r}")
        value = data[item.name]
        hint = hints.get(item.name, item.type)
        if value is None:
            if not _hint_contains(hint, type(None)):
                raise ValueError(f"export option {item.name!r} cannot be None")
        elif _hint_contains(hint, Path):
            if not isinstance(value, str):
                raise ValueError(f"export option {item.name!r} must be a path string or None")
            value = Path(value)
        elif _hint_contains(hint, bool) and not _hint_contains(hint, int):
            if type(value) is not bool:
                raise ValueError(f"export option {item.name!r} must be a boolean")
        elif _hint_contains(hint, int) and not _hint_contains(hint, bool):
            if type(value) is not int:
                raise ValueError(f"export option {item.name!r} must be an integer or None")
        elif _hint_contains(hint, dict):
            if not isinstance(value, dict):
                raise ValueError(f"export option {item.name!r} must be a JSON object or None")
        kwargs[item.name] = value
    return ExportOptions(**kwargs)


def _export_channels(channels):
    if not channels:
        raise RuntimeError("rank export requires established fabric channels")
    return [dict(fd=channel.connection.fileno(), key=list(channel.key),
                 send_role=channel.send_role.decode("ascii"),
                 receive_role=channel.receive_role.decode("ascii"),
                 sent=channel.sent, received=channel.received) for channel in channels]


def _restore_export_channels(channels, states):
    if len(channels) != len(states):
        raise RuntimeError("native export channel count differs")
    for channel, state in zip(channels, states, strict=True):
        channel.sent, channel.received = state["sent"], state["received"]


def _release_exported_rank_resources(model, storage, core) -> None:
    """Release captured GPU weights, graphs, and host regions once a rank's export is staged on disk."""
    from .host_memory import release_unused

    if core is not None and hasattr(core, "owners"):
        core.owners = ()
    close_model = getattr(model, "close", None)
    if callable(close_model):
        close_model()
    if storage is not None:
        for region in getattr(storage, "host_regions", ()):
            region.close()
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_initialized():
        torch.cuda.empty_cache()
    release_unused()


def send_export_sources(control, core, inventory, *, channels):
    """Lend sockets exclusively to native export until every I/O worker returns."""
    import flare_heliopause

    states = flare_heliopause.export_send_rank(
        core.native_output, json.dumps(inventory), control.fileno(),
        json.dumps(_export_channels(channels)), (control, channels, core))
    _restore_export_channels(channels, json.loads(states))


def _rdma_devices():
    devices = []
    for device in sorted(Path("/sys/class/infiniband").glob("*")):
        try:
            if "ACTIVE" in (device / "ports" / "1" / "state").read_text():
                devices.append(device.name)
        except OSError:
            continue
    return devices


def local_topology(gpu):
    """What a rank reports about its host: identity, its GPU, and its active RDMA devices."""
    return {"host": socket.gethostname(),
            "boot_id": Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
            "gpu": {"name": gpu.name, "uuid": gpu.uuid, "total_bytes": gpu.total_bytes,
                    "free_bytes": gpu.free_bytes, "capability": list(gpu.capability),
                    "integrated": gpu.integrated},
            "rdma": _rdma_devices()}


def topology_gpu(topology, index):
    from ignition.planning import Gpu

    gpu = topology["gpu"]
    return Gpu(index, gpu["name"], gpu["uuid"], gpu["total_bytes"], gpu["free_bytes"],
               tuple(gpu["capability"]), integrated=bool(gpu.get("integrated", False)))


def interface_of(address):
    """Name of the local interface that holds an IPv4 address, for Gloo's device selection."""
    probe = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        for _, name in socket.if_nameindex():
            try:
                packed = fcntl.ioctl(probe.fileno(), 0x8915, struct.pack("256s", name[:15].encode()))  # SIOCGIFADDR
            except OSError:
                continue
            if socket.inet_ntoa(packed[20:24]) == address:
                return name
    finally:
        probe.close()
    raise RuntimeError(f"no local interface holds {address}")


def _use_interface(address):
    # Gloo binds its sockets to the interface that reaches rank zero.
    os.environ["GLOO_SOCKET_IFNAME"] = interface_of(address)


def parse_address(text):
    if not isinstance(text, str) or text.startswith("-"):
        raise ValueError(f"rank rendezvous address must be IPv4:PORT; got {text!r}")
    host, colon, port = text.rpartition(":")
    if not colon or not port.isascii() or not port.isdigit():
        raise ValueError(f"rank rendezvous address must be IPv4:PORT; got {text!r}")
    port_num = int(port)
    if not 0 <= port_num <= 65535:
        raise ValueError(f"rank rendezvous port must be 0..65535; got {port_num}")
    try:
        ipaddress.IPv4Address(host)
    except ValueError as error:
        raise ValueError(f"rank rendezvous address must be IPv4:PORT; got {text!r}") from error
    return host, port_num


def _watch_until_closed(sockets, finished, reason, *, cleanup=None):
    """Exit this process when another rank's connection closes before coordinated shutdown."""
    def watch():
        poller = select.poll()
        for sock in sockets:
            poller.register(sock.fileno(), select.POLLRDHUP | select.POLLHUP | select.POLLERR)
        while True:
            events = poller.poll(200)
            if finished.is_set():
                return
            if events:
                print(f"flare: {reason}", flush=True)
                if cleanup is not None:
                    cleanup()
                os._exit(1)

    thread = threading.Thread(target=watch, name="flare-rank-lifetime", daemon=True)
    thread.start()
    return thread


@dataclass
class _Peer:
    rank: int
    topology: dict
    control: AuthChannel
    executor: AuthChannel | None = None


def _validate_b12x_environment(environment):
    if not environment:
        return {}
    resolved = dict(environment)
    if any(not isinstance(name, str) or not name.startswith("B12X_")
           or name == "B12X_COMPILE_CACHE_DIR" or not isinstance(value, str)
           for name, value in resolved.items()):
        raise ValueError("b12x environment settings must map non-cache B12X_ names to string values")
    return resolved


def _remap_peer_config(config, *, kernel_cache):
    if config is None or kernel_cache is None or not hasattr(config, "kernel_cache"):
        return config
    local_cache = Path(kernel_cache)
    if is_dataclass(config) and not isinstance(config, type):
        return replace(config, kernel_cache=local_cache)
    setattr(config, "kernel_cache", local_cache)
    return config


def ignition_child_command(child_argv):
    """Build an executable argv prefix invoking the current Ignition entrypoint."""
    argv0 = sys.argv[0] if sys.argv else ""
    if argv0 and Path(argv0).is_file() and os.access(argv0, os.X_OK):
        return [argv0, *child_argv]
    main_mod = sys.modules.get("__main__")
    spec = getattr(main_mod, "__spec__", None)
    if spec is not None and getattr(spec, "name", None):
        return [sys.executable, "-m", spec.name, *child_argv]
    return [sys.executable, "-m", "ignition.cli", *child_argv]


def bind_rendezvous_socket(host: str):
    """Bind an inheritable TCP listening socket on an ephemeral port of `host`."""
    sock = socket.create_server((host, 0), reuse_port=False)
    try:
        os.set_inheritable(sock.fileno(), True)
        port = int(sock.getsockname()[1])
        return sock, f"{host}:{port}"
    except BaseException:
        sock.close()
        raise


def bind_parent_death_signal(expected_ppid: int) -> bool:
    """Ask the Linux kernel to send SIGTERM if the supervising parent process dies.

    Returns False if the parent has already exited before `prctl` took effect.
    """
    if sys.platform != "linux":
        return True
    import ctypes
    import signal

    pr_set_pdeathsig = 1
    try:
        libc = ctypes.CDLL(None, use_errno=True)
        prctl = libc.prctl
        prctl.argtypes = [ctypes.c_int, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_ulong]
        prctl.restype = ctypes.c_int
        prctl(pr_set_pdeathsig, signal.SIGTERM, 0, 0, 0)
    except (OSError, AttributeError):
        return os.getppid() == expected_ppid
    return os.getppid() == expected_ppid


def _terminate_process_group(proc, *, grace_seconds: float = 5.0):
    import signal

    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except OSError:
        try:
            proc.terminate()
        except OSError:
            return
    try:
        proc.wait(timeout=grace_seconds)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except OSError:
            try:
                proc.kill()
            except OSError:
                return
        try:
            proc.wait(timeout=1.0)
        except subprocess.TimeoutExpired:
            pass


def _validate_topology(topology, reject):
    if not isinstance(topology, dict):
        reject("rank topology must be a JSON object")
    host = topology.get("host")
    boot_id = topology.get("boot_id")
    gpu = topology.get("gpu")
    rdma = topology.get("rdma")
    if not isinstance(host, str) or not host:
        reject("rank topology must include a non-empty host string")
    if not isinstance(boot_id, str) or not boot_id:
        reject("rank topology must include a non-empty boot_id string")
    if not isinstance(gpu, dict):
        reject("rank topology must include a gpu object")
    capability = gpu.get("capability")
    if (
        not isinstance(gpu.get("name"), str)
        or not gpu.get("name")
        or not isinstance(gpu.get("uuid"), str)
        or not gpu.get("uuid")
        or type(gpu.get("total_bytes")) is not int
        or gpu["total_bytes"] <= 0
        or type(gpu.get("free_bytes")) is not int
        or gpu["free_bytes"] < 0
        or not isinstance(capability, list)
        or len(capability) != 2
        or any(type(part) is not int for part in capability)
        or ("integrated" in gpu and type(gpu["integrated"]) is not bool)
    ):
        reject("rank topology gpu object is missing or has invalid required fields")
    if not isinstance(rdma, list) or not all(isinstance(item, str) for item in rdma):
        reject("rank topology must include an rdma device list")


class _RendezvousBase:
    """Shared listener, handshake validation, and peer-topology checks for rank zero."""

    def __init__(self, address, world, *, identity, topology,
                 checkpoint_token_file="~/.config/flare/agent.token", listener_fd=None):
        if type(world) is not int or not 2 <= world <= MAX_WORLD:
            raise ValueError(f"multi-host tensor parallelism requires between 2 and {MAX_WORLD} ranks")
        from .checkpoint_source import token

        self.checkpoint_token_file = checkpoint_token_file
        self._key = token(checkpoint_token_file)
        self.address, self.world = parse_address(address), world
        self.identity, self.topology = identity, topology
        if listener_fd is not None:
            self.listener = socket.socket(fileno=listener_fd)
            bound = self.listener.getsockname()
            if isinstance(bound, tuple) and len(bound) >= 2:
                self.address = (str(bound[0]), int(bound[1]))
        else:
            self.listener = socket.create_server(self.address, reuse_port=False)
        self.peers = {}
        self.stopping = threading.Event()

    @property
    def hosts(self):
        """Boot identity of every rank's host, in rank order."""
        return tuple(topology["boot_id"] for topology in self.topologies)

    @property
    def topologies(self):
        return (self.topology, *(self.peers[rank].topology for rank in range(1, self.world)))

    def _accept_loop(self, is_ready, missing_ranks, *, timeout=None, report=None):
        deadline = None if timeout is None else time.monotonic() + timeout
        while not is_ready():
            remaining = None if deadline is None else deadline - time.monotonic()
            if remaining is not None and remaining <= 0:
                raise TimeoutError(
                    f"tensor-parallel ranks {missing_ranks()} did not join {self.address[0]}:{self.address[1]}"
                )
            self.listener.settimeout(remaining)
            try:
                sock, origin = self.listener.accept()
            except TimeoutError:
                continue
            handshake_deadline = time.monotonic() + _HANDSHAKE_SECONDS
            if deadline is not None:
                handshake_deadline = min(handshake_deadline, deadline)
            try:
                self._admit(sock, origin, report, deadline=handshake_deadline)
            except (OSError, ValueError, KeyError, TypeError, RecursionError, ConnectionError) as error:
                if report is not None:
                    report(f"rejected rank connection from {origin[0]}: {error}")
                sock.close()
        self.listener.close()
        boots = self.hosts
        if len(set(boots)) != len(boots):
            raise ValueError("every multi-host tensor-parallel rank must run on a different host")
        return self.topologies

    def _receive_hello(self, sock, *, deadline=None):
        if deadline is None:
            deadline = time.monotonic() + _HANDSHAKE_SECONDS
        hello = _receive_raw_json(sock, deadline=deadline)

        def reject(reason):
            _send_raw_json(sock, {"accepted": False, "reason": reason}, deadline=deadline)
            raise ValueError(reason)

        if not isinstance(hello, dict):
            reject("rank hello must be a JSON object")
        protocol = hello.get("protocol")
        rank = hello.get("rank")
        world = hello.get("world")
        if type(protocol) is not int or protocol != PROTOCOL:
            reject(f"rank protocol {protocol!r} differs from {PROTOCOL}")
        if type(rank) is not int or not 1 <= rank < self.world:
            reject(f"rank {rank!r} is outside 1..{self.world - 1}")
        if type(world) is not int or world != self.world:
            reject(f"world size {world!r} differs from rank zero's {self.world}")
        return hello, rank, reject

    def _authenticate_peer(
        self, sock, *, channel, rank, reject, deadline=None,
        topology_sha256: str | None = None, session: str | None = None,
    ):
        if deadline is None:
            deadline = time.monotonic() + _HANDSHAKE_SECONDS
        server_nonce = secrets.token_hex(32)
        _send_raw_json(sock, {
            "protocol": PROTOCOL,
            "channel": channel,
            "rank": rank,
            "world": self.world,
            "identity": self.identity,
            "nonce": server_nonce,
        }, deadline=deadline)
        reply = _receive_raw_json(sock, deadline=deadline)
        if not isinstance(reply, dict):
            reject("rank authentication reply must be a JSON object")
        peer_nonce = reply.get("nonce")
        peer_proof = reply.get("proof")
        if (
            not isinstance(peer_nonce, str)
            or len(peer_nonce) != 64
            or not isinstance(peer_proof, str)
            or not peer_proof
        ):
            reject("rank authentication failed")
        binding = {
            "protocol": PROTOCOL,
            "channel": channel,
            "rank": rank,
            "world": self.world,
            "identity": self.identity,
            "server_nonce": server_nonce,
            "peer_nonce": peer_nonce,
            "topology_sha256": topology_sha256,
            "session": session,
        }
        expected_peer_proof = _handshake_proof(self._key, b"rendezvous-peer", **binding)
        if not hmac.compare_digest(peer_proof, expected_peer_proof):
            reject("rank authentication failed")
        server_proof = _handshake_proof(self._key, b"rendezvous-root", **binding)
        _send_raw_json(sock, {"proof": server_proof}, deadline=deadline)
        session_key = _handshake_session_key(self._key, **binding)
        return AuthChannel(sock, session_key, server=True)

    def _admit_control(self, sock, origin, hello, rank, reject, reply, report, *, deadline=None):
        if hello.get("identity") != self.identity:
            reject("source identity differs from rank zero's; every host must run the same checkout")
        _validate_topology(hello.get("topology"), reject)
        auth_channel = self._authenticate_peer(
            sock, channel="control", rank=rank, reject=reject, deadline=deadline,
            topology_sha256=_topology_digest(hello["topology"]),
        )
        _apply_deadline(sock, deadline)
        if rank in self.peers:
            reason = f"rank {rank} has already joined"
            auth_channel.send_json({"accepted": False, "reason": reason})
            raise ValueError(reason)
        auth_channel.send_json(reply)
        auth_channel.settimeout(None)
        auth_channel.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.peers[rank] = _Peer(rank, hello["topology"], auth_channel)
        if report is not None:
            report(f"rank {rank} joined from {hello['topology']['host']} ({origin[0]})")


class HostSessionRendezvous(_RendezvousBase):
    """Rank zero's multi-deployment coordinator: admits peers once and runs sequential child exports.

    Each child deployment runs in fresh child processes on rank zero and participating peers
    (`1..child_world-1`) over a fresh per-child rendezvous port, releasing GPU memory and
    collectives cleanly between deployments while idle ranks wait without touching CUDA.
    """

    def __init__(self, address, world, *, identity, topology,
                 checkpoint_token_file="~/.config/flare/agent.token"):
        super().__init__(
            address, world, identity=identity, topology=topology,
            checkpoint_token_file=checkpoint_token_file,
        )
        self._closed = False

    def accept(self, *, timeout=None, report=None):
        """Wait until every peer rank has knocked for this multi-deployment session."""
        return self._accept_loop(
            lambda: len(self.peers) >= self.world - 1,
            lambda: [rank for rank in range(1, self.world) if rank not in self.peers],
            timeout=timeout,
            report=report,
        )

    def _admit(self, sock, origin, report, *, deadline=None):
        hello, rank, reject = self._receive_hello(sock, deadline=deadline)
        if hello.get("channel") != "control":
            reject(f"unexpected rank channel {hello.get('channel')!r} for multi-deployment session")
        self._admit_control(
            sock, origin, hello, rank, reject, {"accepted": True, "mode": "session"}, report,
            deadline=deadline,
        )

    def run_child(self, child_world, child_rendezvous, *, label, root_runner, cancel_root=None):
        """Dispatch one `child_world`-rank child export across peers `1..child_world-1` and run `root_runner`."""
        if not 2 <= child_world <= self.world:
            raise ValueError(f"child world size {child_world} must be in 2..{self.world}")
        active_ranks = list(range(1, child_world))
        try:
            for rank in active_ranks:
                send_json(self.peers[rank].control, {
                    "cmd": "run_child",
                    "rendezvous": child_rendezvous,
                    "world": child_world,
                    "label": label,
                })
        except BaseException:
            self.abort()
            raise

        peer_results = {}
        peer_lock = threading.Lock()
        peer_failed = threading.Event()

        def wait_peer(rank):
            try:
                reply = receive_json(self.peers[rank].control)
                rc = reply.get("exit_code")
                outcome = (0, None) if rc == 0 else (rc if isinstance(rc, int) else 1, reply.get("error"))
            except (OSError, ConnectionError, ValueError) as error:
                outcome = (1, str(error))
            with peer_lock:
                peer_results[rank] = outcome
            if outcome[0] != 0 and not self.stopping.is_set():
                peer_failed.set()
                self.abort()
                if cancel_root is not None:
                    cancel_root()

        waiters = [
            threading.Thread(target=wait_peer, args=(rank,), name=f"flare-session-peer-{rank}", daemon=True)
            for rank in active_ranks
        ]
        for waiter in waiters:
            waiter.start()

        root_error = None
        try:
            root_runner()
        except BaseException as error:
            root_error = error
            self.abort()
            if not peer_failed.is_set():
                raise
        finally:
            deadline = time.monotonic() + (_SHUTDOWN_SECONDS if (root_error is None and not peer_failed.is_set()) else 10.0)
            for waiter in waiters:
                waiter.join(timeout=max(0.1, deadline - time.monotonic()))

        failures = []
        for rank in active_ranks:
            if rank not in peer_results:
                failures.append(f"rank {rank}: timed out waiting for peer exit")
            else:
                rc, detail = peer_results[rank]
                if rc != 0:
                    suffix = f" ({detail})" if detail else ""
                    failures.append(f"rank {rank}: exited with code {rc}{suffix}")
        if failures:
            self.abort()
            raise RuntimeError(f"{label} peer export failed: {'; '.join(failures)}")
        if root_error is not None:
            raise root_error

    def finish(self):
        """Notify every peer that all child deployments succeeded and close the session."""
        if self._closed:
            return
        self.stopping.set()
        self._closed = True
        try:
            self.listener.close()
        except OSError:
            pass
        for rank in range(1, self.world):
            peer = self.peers.get(rank)
            if peer is None:
                continue
            try:
                send_json(peer.control, {"cmd": "finish"})
            except OSError:
                pass
            try:
                peer.control.close()
            except OSError:
                pass

    def abort(self):
        """Close the session immediately so every peer terminates any active child export."""
        if self._closed:
            return
        self.stopping.set()
        self._closed = True
        try:
            self.listener.close()
        except OSError:
            pass
        for peer in self.peers.values():
            for sock in (peer.control, peer.executor):
                if sock is not None:
                    try:
                        sock.shutdown(socket.SHUT_RDWR)
                    except OSError:
                        pass
                    try:
                        sock.close()
                    except OSError:
                        pass


class HostRendezvous(_RendezvousBase):
    """Rank zero's listener: admits one process per peer rank, each on its own host."""

    def __init__(self, address, world, *, identity, topology, checkpoint_token_file="~/.config/flare/agent.token",
                 checkpoint_fabric=None, b12x_environment=(), listener_fd=None):
        super().__init__(
            address, world, identity=identity, topology=topology,
            checkpoint_token_file=checkpoint_token_file, listener_fd=listener_fd,
        )
        self.checkpoint_fabric = checkpoint_fabric
        self.b12x_environment = _validate_b12x_environment(b12x_environment)
        self.session = secrets.token_hex(16)
        self.store = None

    def accept(self, *, timeout=None, report=None):
        """Wait until every peer rank has knocked and opened its executor connection."""
        return self._accept_loop(
            lambda: len(self.peers) >= self.world - 1 and all(peer.executor is not None for peer in self.peers.values()),
            lambda: [
                rank for rank in range(1, self.world)
                if rank not in self.peers or self.peers[rank].executor is None
            ],
            timeout=timeout,
            report=report,
        )

    def _admit(self, sock, origin, report, *, deadline=None):
        hello, rank, reject = self._receive_hello(sock, deadline=deadline)
        if hello.get("channel") == "control":
            self._admit_control(
                sock, origin, hello, rank, reject,
                {"accepted": True, "session": self.session, "b12x_environment": self.b12x_environment},
                report,
                deadline=deadline,
            )
        elif hello.get("channel") == "executor":
            peer = self.peers.get(rank)
            session_id = hello.get("session")
            if (
                not isinstance(session_id, str)
                or not hmac.compare_digest(session_id, self.session)
                or peer is None
                or peer.executor is not None
            ):
                reject(f"rank {rank} executor connection does not match an admitted control connection")
            auth_channel = self._authenticate_peer(
                sock, channel="executor", rank=rank, reject=reject, deadline=deadline,
                session=self.session,
            )
            _apply_deadline(sock, deadline)
            auth_channel.send_json({"accepted": True})
            auth_channel.settimeout(None)
            auth_channel.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            peer.executor = auth_channel
        else:
            reject(f"unknown rank channel {hello.get('channel')!r}")

    def prepare(self, snapshot, config, prepare, *, checkpoint, progress=None, core_storage=None,
                rank_assignments=None):
        """Prepare every rank before returning the root-owned group; any failure ends every rank.

        With `core_storage`, every rank prepares into its own core storage for export.
        Optional `rank_assignments` supplies per-rank ``(config, prepare)`` pairs as either
        a mapping keyed by rank or a callable ``rank -> (config, prepare)``, enabling
        heterogeneous coordinator/compute-peer preparation without altering symmetric TP.
        """
        import torch.distributed as dist

        from ignition.progress import phase

        if dist.is_initialized():
            raise RuntimeError("rank preparation requires exclusive ownership of the control group")
        snapshot = Path(snapshot)
        local = Path(checkpoint.repository)
        if local.is_absolute():
            if snapshot.resolve() != local.resolve():
                raise ValueError(f"local checkpoint directory differs from its declared source: {snapshot}")
        elif snapshot.parent.name != "snapshots" or snapshot.name != checkpoint.revision:
            raise ValueError("multi-host preparation sends peers a Hugging Face checkpoint from the hub cache, "
                             f"not the directory {snapshot}")
        controls = [self.peers[rank].control for rank in range(1, self.world)]
        _watch_until_closed(controls, self.stopping, "a tensor-parallel peer disconnected before shutdown")
        from .checkpoint_source import RootSource, SourceServer

        source = RootSource(snapshot, checkpoint)
        readers = []
        fabric = None
        try:
            key = self._key
            with phase(progress, "Admit checkpoint range readers"):
                if self.checkpoint_fabric is not None:
                    from .checkpoint_fabric import FabricSource

                    fabric = FabricSource(source, key, self.identity, self.world, **self.checkpoint_fabric)
                    for control in controls:
                        send_json(control, {"cmd": "checkpoint-fabric", "config": self.checkpoint_fabric})
                    endpoints = [fabric.transport.endpoint]
                    for control in controls:
                        reply = receive_json(control)
                        if not isinstance(reply, dict) or "endpoint" not in reply:
                            raise RuntimeError("peer did not send its checkpoint fabric endpoint")
                        endpoints.append(reply["endpoint"])
                    for control in controls:
                        send_json(control, {"endpoints": endpoints})
                    fabric.transport.configure(endpoints)
                    for control in controls:
                        if receive_json(control) != {"fabric_ready": True}:
                            raise RuntimeError("peer did not confirm its checkpoint fabric endpoints")
                    if progress is not None:
                        progress(f"checkpoint ranges: fabric TCP, {fabric.streams} streams per peer")
                for rank, control in enumerate(controls, 1):
                    send_json(control, {
                        "cmd": "checkpoint-source",
                        "repository": checkpoint.repository,
                        "revision": checkpoint.revision,
                    })
                    control_sock = control.sock if isinstance(control, AuthChannel) else control
                    reader = SourceServer(source, control_sock, key, rank, self.identity,
                                          transport=None if fabric is None else {"streams": fabric.streams})
                    readers.append(reader)
                    reader.thread.start()
                for reader in readers:
                    reader.wait_ready()
            with phase(progress, "Connect tensor-parallel ranks"):
                _use_interface(self.address[0])
                # Peers connect only after receiving the store's port, so rank zero does not wait for them here.
                self.store = dist.TCPStore(self.address[0], 0, self.world, True, timeout=_PREPARATION_TIMEOUT,
                                           wait_for_workers=False)
                from .core_snapshot import _OPTIONS

                active_options = _OPTIONS.get()

                def _assignment_for(rank):
                    if rank_assignments is None:
                        return config, prepare
                    if callable(rank_assignments):
                        pair = rank_assignments(rank)
                    else:
                        if rank not in rank_assignments:
                            raise KeyError(f"missing rank assignment for rank {rank}")
                        pair = rank_assignments[rank]
                    if not isinstance(pair, tuple) or len(pair) != 2:
                        raise ValueError(
                            f"rank assignment for rank {rank} must be a (config, prepare) 2-tuple"
                        )
                    return pair

                root_config, root_prepare = _assignment_for(0)
                for rank, control in enumerate(controls, 1):
                    peer_config, peer_prepare = _assignment_for(rank)
                    assignment = {"store": (self.address[0], self.store.port),
                                  "config": peer_config, "prepare": peer_prepare,
                                  "exporting": core_storage is not None,
                                  "export_options": active_options}
                    send_assignment(control, assignment)
                dist.init_process_group("gloo", store=self.store, rank=0, world_size=self.world,
                                        timeout=_PREPARATION_TIMEOUT)
            model = root_prepare(snapshot, root_config, rank=0, group=dist.group.WORLD, progress=progress,
                                 **({} if core_storage is None else {"core_storage": core_storage}))
            if getattr(root_config, "retain_graphs", False):
                model.export_manifest()
            else:
                model.manifest()
            # Loading owns each socket's reader until its authenticated end marker is acknowledged.
            for reader in readers:
                reader.join()
            if fabric is not None:
                fabric.join()
            with phase(progress, "Wait for tensor-parallel ranks", total=len(controls)) as stage:
                reports = []
                for control in controls:
                    message = receive_json(control)
                    if not isinstance(message, dict) or "report" not in message:
                        raise RuntimeError(f"peer preparation failed: {message}")
                    reports.append(message["report"])
                    stage.update(advance=1)
            group = HostRankGroup(self, model, reports,
                                  checkpoint_fabric=fabric if core_storage is not None else None)
            if core_storage is not None:
                fabric = None  # The group owns the authenticated channels through export.
            return group
        except BaseException:  # noqa: BLE001 - Preparation interruption must end every rank.
            traceback.print_exc()
            print("flare: terminating tensor-parallel rank group: preparation failed", flush=True)
            os._exit(1)
        finally:
            if fabric is not None:
                fabric.close()
            source.close()

    def finish(self):
        """Wait for every peer to report its exit, then release the rendezvous."""
        import torch.distributed as dist

        self.stopping.set()
        deadline = time.monotonic() + _SHUTDOWN_SECONDS
        failures = []
        for rank in range(1, self.world):
            peer = self.peers[rank]
            peer.control.settimeout(max(1.0, deadline - time.monotonic()))
            try:
                message = receive_json(peer.control)
                if not isinstance(message, dict) or message.get("exit") != 0:
                    failures.append(f"rank {rank}: {message}")
            except (OSError, ConnectionError, EOFError, ValueError) as error:
                failures.append(f"rank {rank}: {error}")
        for peer in self.peers.values():
            for sock in (peer.control, peer.executor):
                if sock is not None:
                    sock.close()
        if dist.is_initialized():
            dist.destroy_process_group()
        self.store = None
        if failures:
            raise RuntimeError(f"tensor-parallel peers did not exit cleanly: {failures}")


class HostRankGroup:
    """Root model and its remote peers through native coordinated shutdown."""

    def __init__(self, rendezvous, model, reports, *, checkpoint_fabric=None):
        self.rendezvous, self.model = rendezvous, model
        self.memory_report = {"world_size": rendezvous.world, "ranks": [model.memory_report, *reports]}
        self._started = self._closed = False
        self.checkpoint_fabric = checkpoint_fabric

    def _close_checkpoint_fabric(self):
        if self.checkpoint_fabric is not None:
            self.checkpoint_fabric.close()
            self.checkpoint_fabric = None

    @property
    def controls(self):
        return [self.rendezvous.peers[rank].control for rank in range(1, self.rendezvous.world)]

    @property
    def connections(self):
        return [self.rendezvous.peers[rank].executor for rank in range(1, self.rendezvous.world)]

    def manifest(self):
        return self.model.manifest()

    def export(self, path, *, options, export_id, images, storage, publisher, progress=None,
               form='directory', staging=None, cluster_topology=None,
               peer_group_size=None, rank_roles=None):
        """Combine rank manifests, receiving only content absent from the coordinator cache."""
        import flare_heliopause
        from ignition.progress import phase
        from .core_snapshot import _OPTIONS, bind_export_options
        from .core_file import combine
        from .runtime_core import export_model
        from .memory_inventory import print_inventory

        if self._started or self._closed:
            raise RuntimeError("prepared rank group has already been consumed or closed")
        if publisher is None:
            raise ValueError("final model publication requires a signing publisher")
        if self.checkpoint_fabric is None:
            raise RuntimeError("multi-host export requires established checkpoint fabric channels")
        # Cache-only exports require the configured core cache; throwaway child exports
        # written directly to `path` may omit the cache unless `--no-weights` or
        # `--reuse-weights` needs it.
        settings = _OPTIONS.get()
        cache_only = path is None
        if settings is None or (settings.cache is None and (cache_only or settings.no_weights or settings.reuse_weights is not None)):
            raise RuntimeError("export requires the configured core cache")
        native_stage = flare_heliopause.NativeExportStage(
            None if cache_only else Path(path), staging, settings.cache)
        try:
            roots = [Path(native_stage.rank_path(rank))
                     for rank in range(self.rendezvous.world)]
            for control in self.controls:
                send_json(control, {
                    "cmd": "export",
                    "options": options,
                    "settings": _encode_export_options(settings),
                })
            with bind_export_options(settings):
                core = export_model(self.model, images, storage, roots[0], options=options,
                                       progress=progress, sources=True)
                root_inventory = core.memory_inventory
                # Rank zero's cache objects must outlive the prepared model: retain
                # them before releasing local GPU/host preparation storage so peer
                # reception does not compete with resident weights on unified memory.
                with phase(progress, "Release local preparation resources"):
                    if settings.cache is not None:
                        native_stage.retain_sources([roots[0]])
                    _release_exported_rank_resources(self.model, storage, core)
                    core = None
                channels = [[self.checkpoint_fabric.readers[rank, stream].channel
                             for stream in range(self.checkpoint_fabric.streams)]
                            for rank in range(1, self.rendezvous.world)]
                requests = [dict(control_fd=control.fileno(), channels=_export_channels(rank_channels),
                                 destination=str(roots[rank]))
                            for rank, (control, rank_channels) in enumerate(zip(self.controls, channels, strict=True), 1)]
                receive_cache = settings.cache
                if receive_cache is None:
                    receive_cache = Path(native_stage.path) / "receive-cache"
                    receive_cache.mkdir(parents=True, exist_ok=True)
                try:
                    receive_args = (
                        json.dumps(requests), receive_cache, settings.no_weights,
                        (self.controls, channels, self.checkpoint_fabric), native_stage,
                    )
                    if settings.lcm_atom_dir is not None:
                        received = json.loads(flare_heliopause.export_receive_ranks(
                            *receive_args, settings.lcm_atom_dir))
                    else:
                        received = json.loads(flare_heliopause.export_receive_ranks(*receive_args))
                    for rank_channels, result in zip(channels, received, strict=True):
                        _restore_export_channels(rank_channels, result["channels"])
                finally:
                    self._close_checkpoint_fabric()
                inventories = [root_inventory, *(result["inventory"] for result in received)]
                for rank, result in enumerate(received, 1):
                    report = result["stats"]
                    if progress is not None:
                        progress(f"received rank {rank} export: {report['payload_bytes'] / (1 << 30):.2f} GiB "
                                 f"via {report['transport']} ({report['streams']} streams, "
                                 f"{report['payload_seconds']:.2f}s, {report['payload_gbps']:.2f} Gbit/s)")
                with phase(progress, "Release preparation resources"):
                    self.close()
                # The stage retains the received and local cache-object leases, so
                # `combine` still sees them after peer processes exit.
                if cluster_topology is None and peer_group_size is None and rank_roles is None:
                    meta = getattr(self.model, "cluster_metadata", None)
                    if isinstance(meta, dict) and meta.get("topology") in (2, "TOPOLOGY_HUB_SPOKE"):
                        cluster_topology = 2
                        peer_group_size = int(meta.get("peer_group_size", self.rendezvous.world - 1))
                        raw_roles = meta.get("rank_roles", ())
                        role_map = {
                            "RANK_ROLE_UNSPECIFIED": 0,
                            "RANK_ROLE_COORDINATOR": 1,
                            "RANK_ROLE_COMPUTE_PEER": 2,
                        }
                        if raw_roles:
                            rank_roles = [
                                int(role_map[r] if isinstance(r, str) else r)
                                for r in raw_roles
                            ]
                        else:
                            rank_roles = [1, *(2 for _ in range(self.rendezvous.world - 1))]
                if cluster_topology is None and peer_group_size is None and rank_roles is None:
                    cluster_spec = (self.rendezvous.world, export_id)
                else:
                    cluster_spec = {"world": self.rendezvous.world, "export_id": export_id}
                    if cluster_topology is not None:
                        cluster_spec["topology"] = int(cluster_topology)
                    if peer_group_size is not None:
                        cluster_spec["peer_group_size"] = int(peer_group_size)
                    elif cluster_topology == 2:
                        cluster_spec["peer_group_size"] = self.rendezvous.world - 1
                    if rank_roles is not None:
                        cluster_spec["rank_roles"] = [int(r) for r in rank_roles]
                    elif cluster_topology == 2:
                        cluster_spec["rank_roles"] = [
                            1, *(2 for _ in range(self.rendezvous.world - 1))
                        ]
                result = combine(None if cache_only else path, roots, [], publisher=publisher,
                                 cluster=cluster_spec, form=form,
                                 cache_only=cache_only)
            print_inventory(inventories, console=getattr(progress, "console", None))
        finally:
            with phase(progress, "Clear export staging"):
                native_stage.close()
        return result

    def start_server(self, *, bind="127.0.0.1:8000", template_defaults=None, options=None):
        if self._started or self._closed:
            raise RuntimeError("prepared rank group has already been consumed or closed")
        try:
            self._close_checkpoint_fabric()
            for control in self.controls:
                send_json(control, {"cmd": "serve"})
            self._started = True
            return self.model.start_server(bind=bind, template_defaults=template_defaults,
                                           peers=self.connections, options=options)
        except BaseException:  # noqa: BLE001 - Startup failure can strand peer collectives.
            traceback.print_exc()
            print("flare: terminating tensor-parallel rank group: native startup failed", flush=True)
            os._exit(1)

    def start_direct(self, *, eager):
        """Hand every peer to Ignition's diagnostic step loop; returns the executor connections that carry its steps.

        Rank zero then sends each step it decides over these connections, and
        every rank executes the same steps in order. Rank zero sends the loop's
        stop message before closing the group.
        """
        if self._started or self._closed:
            raise RuntimeError("prepared rank group has already been consumed or closed")
        self._close_checkpoint_fabric()
        for control in self.controls:
            send_json(control, {"cmd": "direct", "eager": bool(eager)})
        self._started = True
        return self.connections

    def close(self):
        if self._closed:
            return
        self.rendezvous.stopping.set()
        try:
            self._close_checkpoint_fabric()
            if not self._started:
                for control in self.controls:
                    send_json(control, {"cmd": "close"})
            self.model.close()
            self.rendezvous.finish()
            self._closed = True
        except BaseException:  # noqa: BLE001 - Failed drain requires process-level reclamation.
            traceback.print_exc()
            print("flare: terminating tensor-parallel rank group: cleanup could not confirm drain", flush=True)
            os._exit(1)

    def __enter__(self):
        return self

    def __exit__(self, kind, value, traceback):
        self.close()


def knock(address, rank, world, *, identity, topology,
          checkpoint_token_file="~/.config/flare/agent.token", timeout=600.0, report=None):
    """Join rank zero's rendezvous, retrying until it listens.

    Returns the authenticated control channel, executor channel (or None for
    multi-deployment sessions), and validated recipe `b12x_environment` mapping.
    """
    from .checkpoint_source import token

    key = token(checkpoint_token_file)
    host, port = parse_address(address)
    deadline = time.monotonic() + timeout

    def connect(channel, hello, *, topology_sha256=None, session=None):
        while True:
            try:
                sock = socket.create_connection((host, port), timeout=_HANDSHAKE_SECONDS)
                break
            except OSError:
                if time.monotonic() > deadline:
                    raise
                time.sleep(1.0)
        try:
            handshake_deadline = time.monotonic() + _HANDSHAKE_SECONDS
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            _send_raw_json(sock, hello, deadline=handshake_deadline)
            challenge = _receive_raw_json(sock, deadline=handshake_deadline)
            if not isinstance(challenge, dict):
                raise ValueError("rank zero handshake message must be a JSON object")
            if challenge.get("accepted") is False:
                raise RuntimeError(f"rank zero rejected rank {rank}: {challenge.get('reason')}")
            if (
                challenge.get("protocol") != PROTOCOL
                or challenge.get("channel") != channel
                or challenge.get("rank") != rank
                or challenge.get("world") != world
                or challenge.get("identity") != identity
            ):
                raise ValueError("rank zero handshake parameters differ")
            server_nonce = challenge.get("nonce")
            if not isinstance(server_nonce, str) or len(server_nonce) != 64:
                raise ValueError("rank zero handshake nonce is invalid")
            peer_nonce = secrets.token_hex(32)
            binding = {
                "protocol": PROTOCOL,
                "channel": channel,
                "rank": rank,
                "world": world,
                "identity": identity,
                "server_nonce": server_nonce,
                "peer_nonce": peer_nonce,
                "topology_sha256": topology_sha256,
                "session": session,
            }
            peer_proof = _handshake_proof(key, b"rendezvous-peer", **binding)
            _send_raw_json(sock, {"nonce": peer_nonce, "proof": peer_proof}, deadline=handshake_deadline)
            verify = _receive_raw_json(sock, deadline=handshake_deadline)
            if not isinstance(verify, dict):
                raise ValueError("rank zero authentication failed")
            if verify.get("accepted") is False:
                raise RuntimeError(f"rank zero rejected rank {rank}: {verify.get('reason')}")
            expected_server_proof = _handshake_proof(key, b"rendezvous-root", **binding)
            server_proof = verify.get("proof")
            if not isinstance(server_proof, str) or not hmac.compare_digest(server_proof, expected_server_proof):
                raise ValueError("rank zero authentication failed")
            session_key = _handshake_session_key(key, **binding)
            auth_channel = AuthChannel(sock, session_key, server=False)
            _apply_deadline(sock, handshake_deadline)
            reply = auth_channel.receive_json()
            if not isinstance(reply, dict) or not reply.get("accepted"):
                reason = reply.get("reason") if isinstance(reply, dict) else reply
                raise RuntimeError(f"rank zero rejected rank {rank}: {reason}")
            auth_channel.settimeout(None)
            return auth_channel, reply
        except BaseException:
            sock.close()
            raise

    control, reply = connect(
        "control",
        {"protocol": PROTOCOL, "channel": "control", "rank": rank, "world": world,
         "identity": identity, "topology": topology},
        topology_sha256=_topology_digest(topology),
    )
    if reply.get("mode") == "session":
        if report is not None:
            report(f"joined rank zero multi-deployment session at {host}:{port} as rank {rank} of {world}")
        return control, None, None
    try:
        b12x_environment = _validate_b12x_environment(reply.get("b12x_environment"))
        session_id = reply.get("session")
        if not isinstance(session_id, str) or not session_id:
            raise ValueError("rank zero session identifier is invalid")
        executor, _ = connect(
            "executor",
            {"protocol": PROTOCOL, "channel": "executor", "rank": rank, "world": world,
             "session": session_id},
            session=session_id,
        )
    except BaseException:
        control.close()
        raise
    if report is not None:
        report(f"joined rank zero at {host}:{port} as rank {rank} of {world}")
    return control, executor, b12x_environment


def serve_peer_session(control, *, rank, gpu, world=None, config=None, checkpoint_token_file=None,
                       progress=None, runner=None):
    """Supervise fresh child `ignition join` processes for a multi-deployment export session."""
    import signal

    finished = threading.Event()
    child_active = threading.Event()
    proc_lock = threading.Lock()
    active_proc = [None]
    disconnected = threading.Event()
    terminated_signal = [None]

    def _stop_active_child(*, grace_seconds: float):
        with proc_lock:
            proc = active_proc[0]
        if proc is not None and proc.poll() is None:
            _terminate_process_group(proc, grace_seconds=grace_seconds)

    def watch_disconnect():
        poller = select.poll()
        poller.register(control.fileno(), select.POLLRDHUP | select.POLLHUP | select.POLLERR)
        while not finished.is_set():
            events = poller.poll(200)
            if finished.is_set():
                return
            if events and child_active.is_set():
                disconnected.set()
                _stop_active_child(grace_seconds=5.0)
                return

    previous_sigterm = None
    install_sigterm = threading.current_thread() is threading.main_thread()
    if install_sigterm:
        def _handle_sigterm(signum, _frame):
            # Avoid acquiring proc_lock or Event locks inside a signal handler;
            # unwinding via SystemExit runs the finally blocks below once.
            terminated_signal[0] = signum
            raise SystemExit(128 + signum)

        previous_sigterm = signal.signal(signal.SIGTERM, _handle_sigterm)

    watcher = threading.Thread(target=watch_disconnect, name="flare-peer-session-watch", daemon=True)
    watcher.start()
    try:
        while True:
            try:
                command = receive_json(control)
            except (OSError, ConnectionError, ValueError):
                return 1
            if not isinstance(command, dict):
                raise RuntimeError("peer session command must be a JSON object")
            cmd = command.get("cmd")
            if cmd == "finish":
                if progress is not None:
                    progress("multi-deployment session complete")
                return 0
            if cmd != "run_child":
                raise RuntimeError(f"unexpected peer session command {cmd!r}")
            child_rv = command.get("rendezvous")
            child_host, child_port = parse_address(child_rv)
            if not 1 <= child_port <= 65535:
                raise ValueError(f"invalid child rendezvous port {child_port}")
            canonical_rv = f"{child_host}:{child_port}"
            peer_addr = control.getpeername()
            if isinstance(peer_addr, tuple) and len(peer_addr) >= 2 and child_host != peer_addr[0]:
                raise ValueError(
                    f"child rendezvous host {child_host!r} differs from rank zero peer {peer_addr[0]!r}"
                )
            raw_world = command.get("world")
            if type(raw_world) is not int or not 2 <= raw_world <= MAX_WORLD or raw_world <= rank:
                raise ValueError(f"invalid child world size {raw_world!r} for rank {rank}")
            if world is not None and raw_world > world:
                raise ValueError(f"child world size {raw_world} exceeds session world {world}")
            child_world = raw_world
            label = command.get("label", f"tp{child_world}")
            if not isinstance(label, str) or not label or len(label) > 128 or any(ord(ch) < 32 for ch in label):
                raise ValueError(f"invalid child deployment label {label!r}")
            if progress is not None:
                progress(f"starting {label} child join (ranks={child_world}, rendezvous={canonical_rv})")
            child_argv = [
                "join", canonical_rv,
                "--rank", str(rank),
                "--ranks", str(child_world),
                "--gpu", str(gpu),
            ]
            if config is not None:
                child_argv.extend(["--config", str(config)])
            if checkpoint_token_file is not None:
                child_argv.extend(["--checkpoint-token-file", str(checkpoint_token_file)])
            if runner is None and sys.platform == "linux":
                child_argv.extend(["--_session-parent-pid", str(os.getpid())])
            full_cmd = ignition_child_command(child_argv)
            if runner is not None:
                rc = int(runner(full_cmd, label=label))
            else:
                proc = None
                try:
                    proc = subprocess.Popen(full_cmd, start_new_session=True)
                    with proc_lock:
                        active_proc[0] = proc
                    child_active.set()
                    rc = proc.wait()
                finally:
                    child_active.clear()
                    with proc_lock:
                        active_proc[0] = None
                    if proc is not None and proc.poll() is None:
                        _terminate_process_group(
                            proc,
                            grace_seconds=0.15 if terminated_signal[0] else 5.0,
                        )
            if disconnected.is_set():
                return 1
            try:
                send_json(control, {"exit_code": rc})
            except OSError:
                return 1
            if rc != 0:
                return rc
    finally:
        finished.set()
        _stop_active_child(grace_seconds=0.15 if terminated_signal[0] else 5.0)
        if install_sigterm and previous_sigterm is not None:
            signal.signal(signal.SIGTERM, previous_sigterm)
        try:
            control.close()
        except OSError:
            pass


def serve_peer(control, executor, rank, world, *, hub_cache, progress=None, export_staging=None,
               core_cache=None, kernel_cache=None,
               checkpoint_token_file="~/.config/flare/agent.token", identity=None):
    """Prepare one peer from owned checkpoint metadata and requested source ranges, report
    memory, and serve until coordinated drain.

    Any failure exits the process; rank zero then ends the group.
    """
    import signal

    finished = threading.Event()
    owned_sources = []
    peer_lcm_atom_dir = [None]

    def _cleanup_peer_atom_dir():
        atom_path = peer_lcm_atom_dir[0]
        if atom_path is not None:
            peer_lcm_atom_dir[0] = None
            shutil.rmtree(atom_path, ignore_errors=True)

    def _ensure_peer_atom_dir():
        if peer_lcm_atom_dir[0] is None:
            staging_parent = export_staging if export_staging is not None else core_cache
            if staging_parent is not None:
                Path(staging_parent).mkdir(parents=True, exist_ok=True)
            peer_lcm_atom_dir[0] = Path(
                tempfile.mkdtemp(prefix=f".flare-peer-atoms-r{rank}-", dir=staging_parent)
            )
        return peer_lcm_atom_dir[0]

    _watch_until_closed([control], finished, "rank zero disconnected before shutdown",
                        cleanup=lambda: ([source.close() for source in owned_sources], _cleanup_peer_atom_dir()))
    # Rank zero coordinates shutdown; a terminal interrupt must not end a peer mid-drain.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    source = source_scope = fabric = None
    try:
        from types import SimpleNamespace
        from .checkpoint_source import RemoteSource, token

        command = receive_json(control)
        if isinstance(command, dict) and command.get("cmd") == "checkpoint-fabric":
            from .checkpoint_fabric import FabricTransport

            fabric = FabricTransport(rank, world, **command["config"])
            send_json(control, {"endpoint": fabric.endpoint})
            endpoints_msg = receive_json(control)
            if not isinstance(endpoints_msg, dict) or "endpoints" not in endpoints_msg:
                raise RuntimeError("rank zero did not provide checkpoint fabric endpoints")
            fabric.configure(endpoints_msg["endpoints"])
            send_json(control, {"fabric_ready": True})
            command = receive_json(control)
        if not (isinstance(command, dict) and command.get("cmd") == "checkpoint-source"):
            raise RuntimeError(f"rank zero sent {command!r} before its checkpoint")
        checkpoint_ref = SimpleNamespace(repository=command["repository"], revision=command["revision"])
        control_sock = control.sock if isinstance(control, AuthChannel) else control
        _local_mirror = os.environ.get("FLARE_CHECKPOINT_LOCAL_DIR") or None
        source = RemoteSource(control_sock, token(checkpoint_token_file), rank,
                              source_identity() if identity is None else identity, checkpoint_ref,
                              directory=export_staging, on_created=owned_sources.append, fabric=fabric,
                              **({"local_mirror": _local_mirror} if _local_mirror else {}))
        source_scope = source.activate()
        snapshot = source_scope.__enter__()
        assignment = receive_assignment(control)
        if not isinstance(assignment, dict) or not callable(assignment.get("prepare")):
            raise ValueError("invalid preparation assignment payload")
        config = _remap_peer_config(assignment["config"], kernel_cache=kernel_cache)
        prepare = assignment["prepare"]
        store = assignment.get("store")
        if (
            not isinstance(store, (tuple, list))
            or len(store) != 2
            or not isinstance(store[0], str)
            or type(store[1]) is not int
            or not 1 <= store[1] <= 65535
        ):
            raise ValueError(f"invalid tensor-parallel store address {store!r}")
        store_host, store_port = store
        if hasattr(control, "getpeername"):
            peer_addr = control.getpeername()
            if isinstance(peer_addr, tuple) and len(peer_addr) >= 2 and store_host != peer_addr[0]:
                raise ValueError(
                    f"store host {store_host!r} differs from rank zero peer {peer_addr[0]!r}"
                )
        _use_interface(control.getsockname()[0])
        import torch.distributed as dist

        store = dist.TCPStore(store_host, store_port, world, False, timeout=_PREPARATION_TIMEOUT)
        dist.init_process_group("gloo", store=store, rank=rank, world_size=world, timeout=_PREPARATION_TIMEOUT)
        from .core_snapshot import bind_export_options, export_options as bind_peer_export_options

        recorder = storage = None
        prep_options = assignment.get("export_options")
        prep_lcm_shards = assignment.get("lcm_shards") if prep_options is None else prep_options.lcm_shards
        prep_atom_dir = (
            _ensure_peer_atom_dir()
            if prep_options is not None and prep_options.lcm_atom_dir is not None
            else None
        )
        prep_cache = None if (prep_options is not None and prep_options.cache is None) else core_cache
        if prep_options is not None:
            prep_context = bind_export_options(replace(
                prep_options,
                cache=None if prep_cache is None else Path(prep_cache),
                kernel_cache=None if kernel_cache is None else Path(kernel_cache),
                lcm_atom_dir=prep_atom_dir,
            ))
        elif prep_lcm_shards is not None:
            prep_context = bind_peer_export_options(
                prep_cache,
                kernel_cache=kernel_cache,
                remote_cache=True,
                lcm_shards=prep_lcm_shards,
            )
        else:
            prep_context = contextlib.nullcontext()
        with prep_context:
            if assignment.get("exporting"):
                import torch

                from .module_images import ModuleImages
                from .core_storage import CoreStorage

                recorder = ModuleImages()
                with recorder:
                    torch.cuda.set_device(0)
                    storage = CoreStorage(rank=rank, world=world, device=0, local_ranks=1)
                    with storage:
                        model = prepare(snapshot, config, rank=rank, group=dist.group.WORLD, progress=progress,
                                        core_storage=storage)
            else:
                model = prepare(snapshot, config, rank=rank, group=dist.group.WORLD, progress=progress)
        source.finish(keep_transport=bool(assignment.get("exporting")))
        model.memory_report["checkpoint_source"] = source.report()
        if progress is not None:
            report = source.report()
            progress(f"received {source.stats['payload_bytes'] / (1 << 30):.2f} GiB of checkpoint ranges "
                     f"via {report['transport']} ({source.streams} streams, "
                     f"{report['payload_seconds']:.2f}s, {report['payload_gbps']:.2f} Gbit/s)")
        if getattr(config, "retain_graphs", False):
            model.export_manifest()
        else:
            model.manifest()
        send_json(control, {"report": json.loads(json.dumps(model.memory_report, default=str))})
        command = receive_json(control)
        if isinstance(command, dict) and command.get("cmd") == "export":
            import flare_heliopause
            from .runtime_core import export_model

            options = command["options"]
            settings = _decode_export_options(command.get("settings"))
            if settings is None:
                raise ValueError("export command requires export options")
            native_stage = flare_heliopause.NativeExportStage(
                None, export_staging, core_cache)
            core = None
            try:
                path = Path(native_stage.rank_path(rank))
                # Peer hosts never commit a local model entry; capture transient blobs inside the
                # export stage when rank zero uses the core cache, or stage raw files directly on
                # cacheless throwaway child exports so `combine` does not require a cache root.
                peer_cache = None if settings.cache is None else Path(native_stage.path) / "peer-cache"
                if progress is not None:
                    progress(f"exporting rank {rank}")
                export_atom_dir = _ensure_peer_atom_dir() if settings.lcm_atom_dir is not None else None
                context = bind_export_options(replace(
                    settings,
                    cache=peer_cache,
                    remote_cache=peer_cache is not None,
                    kernel_cache=None if kernel_cache is None else Path(kernel_cache),
                    lcm_atom_dir=export_atom_dir,
                ))
                with context:
                    core = export_model(model, recorder, storage, path, options=options,
                                           progress=progress, bundle_only=True, sources=True)
                inventory = core.memory_inventory
                # Release GPU weights, graphs, and host regions before hashing and
                # streaming staged export artifacts so unified-memory peers do not
                # hold resident model storage during transfer.
                recorder = None
                _release_exported_rank_resources(model, storage, core)
                send_export_sources(control, core, inventory,
                                    channels=[channel for channel, _ in source.channel_stats])
                source.close_transport()
            finally:
                core = None
                native_stage.close()
                _cleanup_peer_atom_dir()
            command = receive_json(control)
            if not (isinstance(command, dict) and command.get("cmd") == "close"):
                raise RuntimeError("exported peer rank only accepts close handoff")
        source.close_transport()
        if fabric is not None:
            fabric.close()
            fabric = None
        if isinstance(command, dict) and command.get("cmd") == "serve":
            if progress is not None:
                progress("serving")
            model.serve_rank(executor, rank=rank, world=world)
            if progress is not None:
                progress("drained")
        elif isinstance(command, dict) and command.get("cmd") == "direct":
            from ignition.direct.executor import serve_peer as serve_direct

            if progress is not None:
                progress("executing rank zero's direct diagnostic steps")
            serve_direct(model, executor, eager=bool(command["eager"]))
            if progress is not None:
                progress("drained")
        elif not (isinstance(command, dict) and command.get("cmd") == "close"):
            raise RuntimeError("invalid prepared rank handoff")
        executor.close()
        model.close()
        if storage is not None:
            for region in storage.host_regions:
                region.close()
        dist.destroy_process_group()
        source_scope.__exit__(None, None, None)
        source_scope = None
        source.close()
        _cleanup_peer_atom_dir()
        finished.set()
        send_json(control, {"exit": 0})
        control.close()
    except BaseException:  # noqa: BLE001 - Never unwind CUDA resources around a stranded collective.
        traceback.print_exc()
        if source_scope is not None:
            source_scope.__exit__(None, None, None)
        if source is not None:
            source.close()
        if fabric is not None:
            fabric.close(check=False)
        _cleanup_peer_atom_dir()
        try:
            send_json(control, {"exit": 1, "error": traceback.format_exc(limit=3)})
        except OSError:
            pass
        os._exit(1)
