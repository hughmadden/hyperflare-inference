# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Rank zero admits each peer rank once, from its own host, running rank zero's sources."""

import threading

import pytest

from ignition.preparation import host_ranks
from ignition.preparation.host_ranks import HostRendezvous, knock


def topology(boot):
    return {"host": boot, "boot_id": boot, "rdma": [],
            "gpu": {"name": "NVIDIA GB10", "uuid": f"GPU-{boot}", "total_bytes": 1 << 37,
                    "free_bytes": 1 << 36, "capability": [12, 1]}}


def rendezvous(world=2):
    owner = HostRendezvous("127.0.0.1:0", world, identity="same", topology=topology("zero"))
    return owner, f"127.0.0.1:{owner.listener.getsockname()[1]}"


def join(address, rank, world=2, *, identity="same", boot=None, results=None):
    try:
        sockets = knock(address, rank, world, identity=identity, topology=topology(boot or f"peer{rank}"),
                        timeout=10)
        if results is not None:
            results.append(sockets)
    except RuntimeError as error:
        if results is not None:
            results.append(error)


@pytest.mark.parametrize("world", [2, 3, 4, 6, 8, 16])
def test_admits_every_peer_rank_with_its_executor_connection(world):
    owner, address = rendezvous(world)
    results = []
    peers = [threading.Thread(target=join, args=(address, rank, world), kwargs={"results": results})
             for rank in reversed(range(1, world))]
    try:
        for peer in peers:
            peer.start()
        topologies = owner.accept(timeout=10)
        for peer in peers:
            peer.join()
        expected = ("zero", *(f"peer{rank}" for rank in range(1, world)))
        assert tuple(item["boot_id"] for item in topologies) == expected
        assert owner.hosts == expected
        assert len(results) == world - 1
        assert all(isinstance(result, tuple) for result in results)
        group = host_ranks.HostRankGroup.__new__(host_ranks.HostRankGroup)
        group.rendezvous = owner
        assert len(group.connections) == len(group.controls) == world - 1
    finally:
        owner.listener.close()
        for peer in owner.peers.values():
            for sock in (peer.control, peer.executor):
                if sock is not None:
                    sock.close()
        for result in results:
            if isinstance(result, tuple):
                result[0].close()
                result[1].close()


@pytest.mark.parametrize("world", [0, 1, -2, 17, True, False, 8.0, "8", None])
def test_rejects_invalid_world_sizes(world):
    with pytest.raises(ValueError, match="between 2 and 16 ranks"):
        HostRendezvous("127.0.0.1:0", world, identity="same", topology=topology("zero"))


@pytest.mark.parametrize("arguments, reason", [
    ({"identity": "other"}, "source identity"),
    ({"world": 4}, "world size"),
])
def test_rejects_peers_that_differ_from_rank_zero(arguments, reason):
    owner, address = rendezvous()
    results = []
    peer = threading.Thread(target=join, args=(address, 1), kwargs={**arguments, "results": results})
    peer.start()
    with pytest.raises(TimeoutError):
        owner.accept(timeout=2)
    peer.join()
    assert isinstance(results[0], RuntimeError) and reason in str(results[0])


def test_rejects_a_second_process_for_an_admitted_rank():
    owner, address = rendezvous(4)
    failures = []

    def admit():
        try:
            owner.accept(timeout=3)
        except TimeoutError as error:
            failures.append(error)

    accepting = threading.Thread(target=admit)
    accepting.start()
    results = []
    join(address, 1, 4, results=results)
    join(address, 1, 4, results=results)
    accepting.join()
    assert isinstance(results[0], tuple) and failures
    assert isinstance(results[1], RuntimeError) and "already joined" in str(results[1])


def test_requires_one_rank_per_host():
    owner, address = rendezvous()
    peer = threading.Thread(target=join, args=(address, 1), kwargs={"boot": "zero"})
    peer.start()
    with pytest.raises(ValueError, match="different host"):
        owner.accept(timeout=10)
    peer.join()


def test_finds_the_interface_holding_an_address():
    assert host_ranks.interface_of("127.0.0.1") == "lo"
    with pytest.raises(RuntimeError):
        host_ranks.interface_of("203.0.113.7")


def test_multi_host_preparation_requires_a_hub_checkpoint(tmp_path):
    from types import SimpleNamespace

    owner, _ = rendezvous()
    owner.listener.close()
    with pytest.raises(ValueError, match="hub cache"):
        owner.prepare(tmp_path / "local-model", None, None,
                      checkpoint=SimpleNamespace(repository="org/model", revision="rev"))


def test_local_checkpoint_source_must_match_its_declared_directory(tmp_path):
    from types import SimpleNamespace

    owner, _ = rendezvous()
    owner.listener.close()
    with pytest.raises(ValueError, match="declared source"):
        owner.prepare(tmp_path / "source", None, None,
                      checkpoint=SimpleNamespace(repository=str(tmp_path / "other"), revision="path-id"))



def test_export_manifest_transfers_only_absent_files(tmp_path):
    from ignition.preparation.core_file import container_header, read_sources, write_sources
    from ignition.preparation.runtime_core_pb2 import ModelIndex, BundleIndex, Span
    from tests.preparation.test_export_transfer import transfer
    import hashlib

    data = container_header(8) + b'weights!'
    weights = tmp_path / (hashlib.sha256(data).hexdigest() + '.safetensors')
    weights.write_bytes(data)
    code = tmp_path / 'code.bin'
    code.write_bytes(b'kernel')
    bundle = BundleIndex(resources={'weights': Span(nbytes=8), 'kernel': Span(offset=4096, nbytes=6)})
    bundle.allocations.add(name='weights', file='weights')
    bundle.modules.add(name='kernel', file='kernel')
    manifest = tmp_path / 'rank.json'
    write_sources(manifest, ModelIndex(version=4, ranks=[bundle]),
                  [(0, weights, 4096, 8), (4096, code, 0, 6)])
    for iteration in range(2):
        destination = tmp_path / f'received-{iteration}' / 'rank.json'
        report = transfer(manifest, destination, tmp_path / 'cache', streams=2, no_weights=iteration == 1)
        assert report['files'] == (2 if iteration == 0 else 1)
        assert report['payload_bytes'] == (len(data) + 6 if iteration == 0 else 6)
        index, locate = read_sources(destination)
        for name, expected in [('weights', b'weights!'), ('kernel', b'kernel')]:
            path, offset, count = locate(index.ranks[0].resources[name])[0]
            assert path.read_bytes()[offset:offset + count] == expected


def test_export_subprocess_reopens_more_sources_than_descriptor_limit(tmp_path):
    import subprocess
    import sys
    from contextlib import ExitStack
    from tests.preparation.test_export_transfer import channels, manifest, receive, sockets, assert_contents

    path, contents = manifest(tmp_path / 'peer', 256, blob=False)
    code = """
import resource, socket, sys
from ignition.preparation.host_ranks import send_export_sources
from ignition.preparation.checkpoint_source import Channel
from tests.preparation.test_export_transfer import core
resource.setrlimit(resource.RLIMIT_NOFILE, (64, resource.getrlimit(resource.RLIMIT_NOFILE)[1]))
with socket.socket(fileno=int(sys.argv[1])) as control:
    control.settimeout(10)
    connections = [socket.socket(fileno=int(fd)) for fd in sys.argv[3:]]
    channels = [Channel(connection, b'k' * 32, server=False) for connection in connections]
    send_export_sources(control, core(sys.argv[2]), {}, channels=channels)
"""
    with ExitStack() as stack:
        control, peer = sockets(stack)
        roots, peers = channels(stack, 2)
        inherited = (peer.fileno(), *(channel.connection.fileno() for channel in peers))
        child = subprocess.Popen([sys.executable, '-c', code, str(peer.fileno()), str(path),
                                  *(str(channel.connection.fileno()) for channel in peers)],
                                 pass_fds=inherited, stderr=subprocess.PIPE)
        peer.close()
        for channel in peers:
            channel.connection.close()
        try:
            report = receive(control, roots, tmp_path / 'received.json', tmp_path / 'cache')
            _, errors = child.communicate(timeout=10)
            assert child.returncode == 0, errors.decode()
            assert report['files'] == 256
            assert_contents(tmp_path / 'received.json', contents)
        finally:
            if child.poll() is None:
                child.kill()
            child.communicate(timeout=10)


def test_cluster_export_combines_received_sources_into_payload_core(tmp_path):
    from helios.tests.signing import publisher
    from ignition.preparation.core_file import combine
    from ignition.preparation.core_snapshot import export_options
    from tests.preparation.test_export_transfer import transfer
    from tests.preparation.payload_fixture import rank_source, manifest, schema
    from safetensors import safe_open

    local = rank_source(tmp_path / 'local', data=b'weights-0')
    remote = rank_source(tmp_path / 'remote', data=b'weights-1')
    received = tmp_path / 'received' / 'rank-1.json'
    report = transfer(remote, received, tmp_path / 'cache', streams=2)
    assert report['files'] == 3
    output = tmp_path / 'core'
    with export_options(tmp_path / 'cache'):
        combine(output, [local, received], [], publisher=publisher(), cluster=(2, 'fixture-cluster'))
    envelope = manifest(output)
    deployment = schema()('DeploymentBody').FromString(envelope.deployments[0].body)
    assert deployment.deployment_id == 'gb202-tp2-cluster'
    assert deployment.cluster.world == 2 and deployment.cluster.export_id == 'fixture-cluster'
    assert len(envelope.ranks) == 2
    contents = set()
    for path in output.rglob('*.safetensors'):
        with safe_open(path, framework='numpy') as file:
            for key in file.keys():
                contents.add(file.get_tensor(key).tobytes())
    assert {b'weights-0', b'weights-1'} <= contents


def test_host_export_cache_only_uses_native_workspace_and_staging(tmp_path, monkeypatch):
    """Cache-only host export passes no destination, propagates staging, and sets cache_only."""
    from pathlib import Path
    from types import SimpleNamespace

    import flare_heliopause
    from ignition.preparation import host_ranks, core_file, runtime_core

    calls = {}

    class Stage:
        def __init__(self, destination, staging, cache):
            calls['stage'] = (destination, staging, cache)
            self.path = str(tmp_path / 'workspace')
            (tmp_path / 'workspace').mkdir(exist_ok=True)

        def rank_path(self, rank):
            return str(tmp_path / 'workspace' / f'rank-{rank}.json')

        def retain_sources(self, paths):
            calls.setdefault('retained', []).append(list(paths))

        def close(self):
            calls['closed'] = True

    def fake_export_model(model, images, storage, path, **kwargs):
        Path(path).write_text('{}')
        return SimpleNamespace(memory_inventory={})

    def fake_combine(destination, roots, peers, **kwargs):
        calls['combine'] = (destination, list(roots), kwargs)
        return SimpleNamespace(model='m', entry='e')

    monkeypatch.setattr(flare_heliopause, 'NativeExportStage', Stage)
    monkeypatch.setattr(runtime_core, 'export_model', fake_export_model)
    monkeypatch.setattr(core_file, 'combine', fake_combine)
    monkeypatch.setattr(host_ranks, 'send_object', lambda control, value: None)
    from ignition.preparation import memory_inventory
    monkeypatch.setattr(memory_inventory, 'print_inventory', lambda *args, **kwargs: None)
    monkeypatch.setattr(host_ranks, '_export_channels', lambda channels: [])
    monkeypatch.setattr(
        flare_heliopause, 'export_receive_ranks',
        lambda requests, cache, no_weights, owners, stage: __import__('json').dumps(
            [{'inventory': {}, 'channels': [{'sent': 0, 'received': 0}], 'stats': {
                'payload_bytes': 0, 'payload_seconds': 0.0, 'payload_gbps': 0.0,
                'streams': 1, 'transport': 'fabric-tcp'}}]))

    group = object.__new__(host_ranks.HostRankGroup)
    control = SimpleNamespace(fileno=lambda: 7)
    group.rendezvous = SimpleNamespace(world=2, peers={1: SimpleNamespace(control=control)})
    group.model = object()
    channel = SimpleNamespace(sent=0, received=0)
    group.checkpoint_fabric = SimpleNamespace(
        readers={(1, 0): SimpleNamespace(channel=channel)}, streams=1, close=lambda: None)
    group._started = False
    group._closed = False
    group._close_checkpoint_fabric = lambda: None
    group.close = lambda: None
    storage = SimpleNamespace(host_regions=[])
    staging = tmp_path / 'staging'

    options = {}

    from ignition.preparation.core_snapshot import export_options
    with export_options(tmp_path / 'cache'):
        result = host_ranks.HostRankGroup.export(
            group, None, options=options, export_id='export', images=None,
            storage=storage, publisher=object(), staging=staging, form='directory')
    assert calls['stage'] == (None, staging, tmp_path / 'cache')
    assert calls['closed'] is True
    destination, _roots, kwargs = calls['combine']
    assert destination is None
    assert kwargs['cache_only'] is True
    assert result.model == 'm'


def test_host_export_without_configured_cache_fails_before_peer_commands(tmp_path, monkeypatch):
    """Missing core-cache configuration fails before any workspace or peer side effect."""
    from types import SimpleNamespace

    import flare_heliopause
    from ignition.preparation import host_ranks

    side_effects = []

    class Stage:
        def __init__(self, *args):
            side_effects.append(('stage', args))

    monkeypatch.setattr(flare_heliopause, 'NativeExportStage', Stage)
    monkeypatch.setattr(host_ranks, 'send_object',
                        lambda control, value: side_effects.append(('send', value)))

    control = SimpleNamespace(fileno=lambda: 7)
    group = object.__new__(host_ranks.HostRankGroup)
    group.rendezvous = SimpleNamespace(world=2, peers={1: SimpleNamespace(control=control)})
    group.model = object()
    group.checkpoint_fabric = SimpleNamespace(readers={}, streams=1, close=lambda: None)
    group._started = False
    group._closed = False

    # No export_options context: settings are absent.
    with pytest.raises(RuntimeError, match='configured core cache'):
        host_ranks.HostRankGroup.export(
            group, None, options={}, export_id='export', images=None,
            storage=SimpleNamespace(host_regions=[]), publisher=object())
    assert side_effects == [], f"peer or workspace side effects: {side_effects}"


def test_host_rendezvous_validates_and_transmits_b12x_environment():
    import socket

    expected = {"B12X_W4A16_A4_PREFILL": "1"}
    owner = HostRendezvous("127.0.0.1:0", 2, identity="same", topology=topology("zero"),
                           b12x_environment=expected)
    address = f"127.0.0.1:{owner.listener.getsockname()[1]}"
    assert owner.b12x_environment == expected

    results = []
    peer = threading.Thread(target=join, args=(address, 1), kwargs={"results": results})
    peer.start()
    try:
        owner.accept(timeout=10)
        peer.join(timeout=10)
        assert len(results) == 1 and isinstance(results[0], tuple)
        control, executor, received = results[0]
        try:
            assert received == expected
        finally:
            control.close()
            executor.close()
    finally:
        for admitted in owner.peers.values():
            for sock in (admitted.control, admitted.executor):
                if sock is not None:
                    sock.close()
        owner.listener.close()

    for bad in ({"OTHER_VAR": "1"}, {"B12X_COMPILE_CACHE_DIR": "/tmp/x"}, {"B12X_FLAG": 1}):
        with pytest.raises(ValueError, match="b12x environment"):
            HostRendezvous("127.0.0.1:0", 2, identity="same", topology=topology("zero"),
                           b12x_environment=bad)

    # knock rejects malformed b12x_environment from rank zero and closes its control socket.
    listener = socket.create_server(("127.0.0.1", 0))
    port = listener.getsockname()[1]

    def bad_server():
        conn, _ = listener.accept()
        with conn:
            host_ranks.receive_json(conn)
            host_ranks.send_json(conn, {
                "accepted": True,
                "session": "s",
                "b12x_environment": {"B12X_COMPILE_CACHE_DIR": "/bad"},
            })

    server = threading.Thread(target=bad_server)
    server.start()
    try:
        with pytest.raises(ValueError, match="b12x environment"):
            knock(f"127.0.0.1:{port}", 1, 2, identity="same", topology=topology("peer1"), timeout=5)
    finally:
        server.join(timeout=5)
        listener.close()


def test_join_applies_b12x_environment_after_knock_before_importing_b12x(tmp_path, monkeypatch):
    from pathlib import Path
    from types import SimpleNamespace

    from ignition.cli import serve
    from ignition.cli.config import Configuration

    peer_cache = tmp_path / "peer-kernels"
    cfg_path = tmp_path / "config.toml"
    cfg_path.write_text(f'[paths]\nkernel_cache = "{peer_cache.as_posix()}"\n')
    config = Configuration.load(cfg_path)
    gpu = SimpleNamespace(index=0, name="NVIDIA GB10", uuid="GPU-peer", total_bytes=1 << 37,
                          free_bytes=1 << 36, capability=(12, 1))
    events = []

    class FakeSocket:
        def __init__(self):
            self.closed = False

        def close(self):
            self.closed = True

    control, executor = FakeSocket(), FakeSocket()
    monkeypatch.setattr(serve.Configuration, "load", lambda path: config)
    monkeypatch.setattr(serve.Host, "discover", lambda: SimpleNamespace(gpus=(gpu,)))
    monkeypatch.setattr(host_ranks, "source_identity", lambda: (events.append("source_identity") or "id"))
    monkeypatch.setattr(host_ranks, "local_topology", lambda g: {"host": "peer"})

    def fake_knock(*args, **kwargs):
        events.append("knock")
        return control, executor, {"B12X_W4A16_A4_PREFILL": "1"}

    def fake_apply(cfg, gpus, b12x=()):
        events.append(("environment.apply", tuple(gpus), dict(b12x)))

    def fake_serve_peer(ctrl, exec_, rank, world, **kwargs):
        events.append(("serve_peer", Path(kwargs["kernel_cache"])))

    monkeypatch.setattr(host_ranks, "knock", fake_knock)
    monkeypatch.setattr(serve.environment, "apply", fake_apply)
    monkeypatch.setattr(host_ranks, "serve_peer", fake_serve_peer)

    args = SimpleNamespace(config=cfg_path, gpu=0, rendezvous="127.0.0.1:29630", rank=1, ranks=2)
    assert serve.join(args) == 0
    assert events == [
        "source_identity",
        "knock",
        ("environment.apply", (gpu,), {"B12X_W4A16_A4_PREFILL": "1"}),
        ("serve_peer", peer_cache),
    ]

    # If environment.apply fails after knock, join closes both rendezvous sockets.
    control2, executor2 = FakeSocket(), FakeSocket()
    monkeypatch.setattr(host_ranks, "knock", lambda *a, **kw: (control2, executor2, {"B12X_W4A16_A4_PREFILL": "1"}))
    monkeypatch.setattr(serve.environment, "apply", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("apply boom")))
    with pytest.raises(RuntimeError, match="apply boom"):
        serve.join(args)
    assert control2.closed and executor2.closed


def test_join_does_not_import_b12x_or_torch_before_environment_apply(tmp_path):
    import subprocess
    import sys

    code = r'''
import sys
from pathlib import Path
from types import SimpleNamespace
from ignition.cli import serve
from ignition.cli.config import Configuration
from ignition.preparation import host_ranks

tmp = Path(sys.argv[1])
cfg = Configuration.load(tmp / "config.toml")
gpu = SimpleNamespace(index=0, name="NVIDIA GB10", uuid="GPU-peer", total_bytes=1 << 37,
                      free_bytes=1 << 36, capability=(12, 1))
serve.Configuration.load = lambda path: cfg
serve.Host.discover = lambda: SimpleNamespace(gpus=(gpu,))
host_ranks.source_identity = lambda: "id"
host_ranks.local_topology = lambda g: {"host": "peer"}
host_ranks.knock = lambda *a, **kw: (SimpleNamespace(close=lambda: None), SimpleNamespace(close=lambda: None),
                                     {"B12X_W4A16_A4_PREFILL": "1"})

def check_apply(configuration, gpus, b12x=()):
    assert "torch" not in sys.modules, "torch imported before environment.apply"
    assert "b12x" not in sys.modules, "b12x imported before environment.apply"
    assert "flashinfer" not in sys.modules, "flashinfer imported before environment.apply"
    assert dict(b12x) == {"B12X_W4A16_A4_PREFILL": "1"}

serve.environment.apply = check_apply
host_ranks.serve_peer = lambda *a, **kw: None
args = SimpleNamespace(config=tmp / "config.toml", gpu=0, rendezvous="127.0.0.1:29630", rank=1, ranks=2)
assert serve.join(args) == 0
'''
    (tmp_path / "config.toml").write_text("")
    result = subprocess.run([sys.executable, "-c", code, str(tmp_path)],
                            capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr


def test_serve_peer_remaps_kernel_cache_and_forwards_export_options(tmp_path, monkeypatch):
    import contextlib
    import signal
    from pathlib import Path
    from types import SimpleNamespace
    import flare_heliopause
    import torch.distributed as dist

    from ignition.preparation import checkpoint_source as transport, core_snapshot, runtime_core
    from ignition.preparation.bootstrap import BasePreparationConfig

    rank0_cache = tmp_path / "rank0-host" / "kernels"
    peer_cache = tmp_path / "peer-host" / "kernels"
    observed = {}

    def prepare(snapshot, config, *, rank, group, progress=None):
        observed["rank"] = rank
        observed["kernel_cache"] = config.kernel_cache
        return SimpleNamespace(memory_report={}, manifest=lambda: None, close=lambda: None)

    class FakeSource:
        def __init__(self, *args, **kwargs):
            self.stats = {"payload_bytes": 0}
            self.streams = 1
            self.channel_stats = []

        def activate(self):
            return contextlib.nullcontext(tmp_path)

        def finish(self, *, keep_transport=False):
            pass

        def report(self):
            return {"transport": "test", "payload_seconds": 0.0, "payload_gbps": 0.0}

        def close_transport(self):
            pass

        def close(self):
            pass

    class FakeStage:
        def __init__(self, destination, staging, cache):
            self.path = str(tmp_path / "stage")
            (tmp_path / "stage").mkdir(exist_ok=True)

        def rank_path(self, rank):
            return str(tmp_path / "stage" / f"rank-{rank}.json")

        def close(self):
            pass

    class Control:
        def getsockname(self):
            return "127.0.0.1", 0

        def close(self):
            pass

    def fake_export_model(*args, **kwargs):
        active = core_snapshot._OPTIONS.get()
        observed["export_kernel_cache"] = active.kernel_cache
        observed["export_remote_cache"] = active.remote_cache
        observed["export_no_weights"] = active.no_weights
        return SimpleNamespace(memory_inventory={}, native_output=None)

    config = BasePreparationConfig(kernel_cache=rank0_cache)
    assignment = {
        "config": config,
        "prepare": prepare,
        "store": ("127.0.0.1", 1234),
        "exporting": False,
    }
    commands = iter((
        ("checkpoint-source", None),
        assignment,
        ("export", {}, core_snapshot.ExportOptions(tmp_path / "rank0-core", no_weights=True, kernel_cache=rank0_cache)),
        "close",
    ))

    monkeypatch.setattr(transport, "RemoteSource", FakeSource)
    monkeypatch.setattr(transport, "token", lambda path: b"test" * 8)
    monkeypatch.setattr(host_ranks, "_watch_until_closed", lambda *args, **kwargs: None)
    monkeypatch.setattr(host_ranks, "_use_interface", lambda *args: None)
    monkeypatch.setattr(host_ranks, "receive_object", lambda *args: next(commands))
    monkeypatch.setattr(host_ranks, "send_object", lambda *args: None)
    monkeypatch.setattr(host_ranks, "send_export_sources", lambda *args, **kwargs: None)
    monkeypatch.setattr(flare_heliopause, "NativeExportStage", FakeStage)
    monkeypatch.setattr(runtime_core, "export_model", fake_export_model)
    monkeypatch.setattr(dist, "TCPStore", lambda *args, **kwargs: None)
    monkeypatch.setattr(dist, "init_process_group", lambda *args, **kwargs: None)
    monkeypatch.setattr(dist, "destroy_process_group", lambda: None)

    previous = signal.getsignal(signal.SIGINT)
    try:
        host_ranks.serve_peer(
            Control(), SimpleNamespace(close=lambda: None), 1, 2,
            hub_cache=tmp_path, export_staging=tmp_path, core_cache=tmp_path / "peer-core",
            kernel_cache=peer_cache, identity="test",
        )
    finally:
        signal.signal(signal.SIGINT, previous)

    assert observed == {
        "rank": 1,
        "kernel_cache": Path(peer_cache),
        "export_kernel_cache": peer_cache,
        "export_remote_cache": True,
        "export_no_weights": True,
    }


def test_serve_peer_binds_lcm_export_options_before_prepare_and_during_export(tmp_path, monkeypatch):
    import contextlib
    import signal
    from pathlib import Path
    from types import SimpleNamespace
    import flare_heliopause
    import torch.distributed as dist

    from ignition.preparation import checkpoint_source as transport, core_snapshot, runtime_core
    from ignition.preparation.bootstrap import BasePreparationConfig

    rank0_cache = tmp_path / "rank0-host" / "kernels"
    peer_cache = tmp_path / "peer-host" / "kernels"
    atom_dir = tmp_path / "atoms"
    observed = {}

    def prepare(snapshot, config, *, rank, group, progress=None):
        active = core_snapshot._OPTIONS.get()
        observed["prep_lcm_shards"] = core_snapshot.current_lcm_shards()
        observed["prep_atom_dir"] = None if active is None else active.lcm_atom_dir
        observed["prep_kernel_cache"] = None if active is None else active.kernel_cache
        observed["prep_reserve_kv_codec_sms"] = core_snapshot.should_reserve_kv_codec_sms()
        return SimpleNamespace(memory_report={}, manifest=lambda: None, close=lambda: None)

    class FakeSource:
        def __init__(self, *args, **kwargs):
            self.stats = {"payload_bytes": 0}
            self.streams = 1
            self.channel_stats = []

        def activate(self):
            return contextlib.nullcontext(tmp_path)

        def finish(self, *, keep_transport=False):
            pass

        def report(self):
            return {"transport": "test", "payload_seconds": 0.0, "payload_gbps": 0.0}

        def close_transport(self):
            pass

        def close(self):
            pass

    class FakeStage:
        def __init__(self, destination, staging, cache):
            self.path = str(tmp_path / "stage")
            (tmp_path / "stage").mkdir(exist_ok=True)

        def rank_path(self, rank):
            return str(tmp_path / "stage" / f"rank-{rank}.json")

        def close(self):
            pass

    class Control:
        def getsockname(self):
            return "127.0.0.1", 0

        def close(self):
            pass

    def fake_export_model(*args, **kwargs):
        active = core_snapshot._OPTIONS.get()
        observed["export_lcm_shards"] = active.lcm_shards
        observed["export_atom_dir"] = active.lcm_atom_dir
        observed["export_remote_cache"] = active.remote_cache
        observed["export_kernel_cache"] = active.kernel_cache
        observed["export_reserve_kv_codec_sms"] = core_snapshot.should_reserve_kv_codec_sms()
        observed["export_progress"] = kwargs.get("progress")
        return SimpleNamespace(memory_inventory={}, native_output=None)

    opts = core_snapshot.ExportOptions(
        tmp_path / "rank0-core",
        no_weights=False,
        kernel_cache=rank0_cache,
        remote_cache=True,
        lcm_atom_dir=atom_dir,
        lcm_shards=4,
        reserve_kv_codec_sms=True,
    )
    assignment = {
        "config": BasePreparationConfig(kernel_cache=rank0_cache),
        "prepare": prepare,
        "store": ("127.0.0.1", 1234),
        "exporting": False,
        "export_options": opts,
    }
    commands = iter((
        ("checkpoint-source", None),
        assignment,
        ("export", {}, opts),
        "close",
    ))

    monkeypatch.setattr(transport, "RemoteSource", FakeSource)
    monkeypatch.setattr(transport, "token", lambda path: b"test" * 8)
    monkeypatch.setattr(host_ranks, "_watch_until_closed", lambda *args, **kwargs: None)
    monkeypatch.setattr(host_ranks, "_use_interface", lambda *args: None)
    monkeypatch.setattr(host_ranks, "receive_object", lambda *args: next(commands))
    monkeypatch.setattr(host_ranks, "send_object", lambda *args: None)
    monkeypatch.setattr(host_ranks, "send_export_sources", lambda *args, **kwargs: None)
    monkeypatch.setattr(flare_heliopause, "NativeExportStage", FakeStage)
    monkeypatch.setattr(runtime_core, "export_model", fake_export_model)
    monkeypatch.setattr(dist, "TCPStore", lambda *args, **kwargs: None)
    monkeypatch.setattr(dist, "init_process_group", lambda *args, **kwargs: None)
    monkeypatch.setattr(dist, "destroy_process_group", lambda: None)

    peer_messages = []
    peer_progress = peer_messages.append
    previous = signal.getsignal(signal.SIGINT)
    try:
        host_ranks.serve_peer(
            Control(), SimpleNamespace(close=lambda: None), 1, 2,
            hub_cache=tmp_path, export_staging=tmp_path, core_cache=tmp_path / "peer-core",
            kernel_cache=peer_cache, identity="test", progress=peer_progress,
        )
    finally:
        signal.signal(signal.SIGINT, previous)

    assert observed == {
        "prep_lcm_shards": 4,
        "prep_atom_dir": atom_dir,
        "prep_kernel_cache": Path(peer_cache),
        "prep_reserve_kv_codec_sms": True,
        "export_lcm_shards": 4,
        "export_atom_dir": atom_dir,
        "export_remote_cache": True,
        "export_kernel_cache": Path(peer_cache),
        "export_reserve_kv_codec_sms": True,
        "export_progress": peer_progress,
    }


def test_host_export_preserves_lcm_and_remote_cache_options_on_rank_zero(tmp_path, monkeypatch):
    from pathlib import Path
    from types import SimpleNamespace

    import flare_heliopause
    from ignition.preparation import core_file, core_snapshot, host_ranks, memory_inventory, runtime_core

    observed = {}

    class Stage:
        def __init__(self, destination, staging, cache):
            self.path = str(tmp_path / "workspace")
            (tmp_path / "workspace").mkdir(exist_ok=True)

        def rank_path(self, rank):
            return str(tmp_path / "workspace" / f"rank-{rank}.json")

        def retain_sources(self, paths):
            pass

        def close(self):
            pass

    def fake_export_model(model, images, storage, path, **kwargs):
        active = core_snapshot._OPTIONS.get()
        observed["active"] = active
        Path(path).write_text("{}")
        return SimpleNamespace(memory_inventory={})

    monkeypatch.setattr(flare_heliopause, "NativeExportStage", Stage)
    monkeypatch.setattr(runtime_core, "export_model", fake_export_model)
    monkeypatch.setattr(core_file, "combine", lambda *a, **kw: SimpleNamespace(model="m", entry="e"))
    monkeypatch.setattr(host_ranks, "send_object", lambda control, value: None)
    monkeypatch.setattr(memory_inventory, "print_inventory", lambda *a, **kw: None)
    monkeypatch.setattr(host_ranks, "_export_channels", lambda channels: [])
    monkeypatch.setattr(
        flare_heliopause, "export_receive_ranks",
        lambda requests, cache, no_weights, owners, stage: __import__("json").dumps(
            [{"inventory": {}, "channels": [{"sent": 0, "received": 0}], "stats": {
                "payload_bytes": 0, "payload_seconds": 0.0, "payload_gbps": 0.0,
                "streams": 1, "transport": "fabric-tcp"}}]),
    )

    group = object.__new__(host_ranks.HostRankGroup)
    control = SimpleNamespace(fileno=lambda: 7)
    group.rendezvous = SimpleNamespace(world=2, peers={1: SimpleNamespace(control=control)})
    group.model = object()
    group.checkpoint_fabric = SimpleNamespace(
        readers={(1, 0): SimpleNamespace(channel=SimpleNamespace(sent=0, received=0))},
        streams=1,
        close=lambda: None,
    )
    group._started = False
    group._closed = False
    group._close_checkpoint_fabric = lambda: None
    group.close = lambda: None
    storage = SimpleNamespace(host_regions=[])

    atom_dir = tmp_path / "atoms"
    kernel_cache = tmp_path / "kernels"
    with core_snapshot.export_options(
        tmp_path / "cache",
        kernel_cache=kernel_cache,
        remote_cache=True,
        lcm_atom_dir=atom_dir,
        lcm_shards=4,
    ):
        host_ranks.HostRankGroup.export(
            group, None, options={}, export_id="export", images=None,
            storage=storage, publisher=object(), staging=tmp_path / "staging", form="directory",
        )

    assert observed["active"].lcm_shards == 4
    assert observed["active"].lcm_atom_dir == atom_dir
    assert observed["active"].remote_cache is True
    assert observed["active"].kernel_cache == kernel_cache

    with core_snapshot.export_options(None), pytest.raises(RuntimeError, match="configured core cache"):
        host_ranks.HostRankGroup.export(
            group, None, options={}, export_id="export", images=None,
            storage=storage, publisher=object(),
        )
