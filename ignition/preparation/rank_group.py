# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Spawn preparation ranks and transfer their lifetime supervision to Rust."""

import contextlib
import os
import signal
import socket
import traceback
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Timer

import torch.distributed as dist
import torch.multiprocessing as mp

from ignition.progress import phase
from .collectives import local_progress_pair
from .cuda_backing import check_cuda_backing
from .tuning_replicas import TuningComplete


# Peers wait here while rank zero compiles the complete serving catalog.
_PREPARATION_TIMEOUT = timedelta(hours=2)


def _arm_fatal_exit():
    # The native supervisor writes to stderr before signalling peers. Its abort
    # binding releases the GIL, so a full pipe need not prevent process exit.
    deadline = Timer(1, os._exit, (1,))
    deadline.daemon = True
    deadline.start()


def abort_export(group, reason="rank export failed; staging retained"):
    """Bypass Python diagnostics and workspace destruction while peers may write."""
    _abort_group(group, reason)


def _abort_group(group, reason):
    try:
        _arm_fatal_exit()
        group.supervisor.abort(reason)
    finally:
        # Peers bind their lifetime to this process before reporting ready.
        # Even a failed timer start or interrupted abort must bypass destructors.
        os._exit(1)


@contextlib.contextmanager
def export_exchange(group):
    """Bound live but stalled peers without starting coordinated shutdown early."""
    # A readable control pipe can contain only part of a reply. Cover the entire
    # exchange, including blocked sends, while the supervisor watches peer exits.
    watchdog = Timer(_PREPARATION_TIMEOUT.total_seconds(), abort_export,
                     (group, "rank export control exchange timed out"))
    watchdog.daemon = True
    watchdog.start()
    try:
        yield
    finally:
        watchdog.cancel()
        # Cancellation alone can race a timeout already entering abort.
        watchdog.join(timeout=1)
        if watchdog.is_alive():
            os._exit(1)


def _use_loopback():
    # Ranks on one host connect over loopback. The hostname can resolve to an address the network
    # later withdraws, such as an expiring IPv6 prefix, which stalls every established connection.
    os.environ["GLOO_SOCKET_IFNAME"] = "lo"


def minimum_across_ranks(value, group):
    """The smallest integer any rank reports, for sizing storage every rank must allocate."""
    if group is None:
        return value
    import torch

    result = torch.tensor(value, dtype=torch.int64)
    dist.all_reduce(result, op=dist.ReduceOp.MIN, group=group)
    return result.item()


def _receive_embedding_tables(control, model, catalog, count):
    from multiprocessing.reduction import recv_handle

    expected = sum(len(table["planes"]) for table in catalog["tables"])
    if count != expected:
        raise ValueError("shared embedding descriptor count differs from its catalog")
    descriptors = []
    try:
        for _ in range(count):
            descriptors.append(recv_handle(control))
        # Equal catalogs share physical RAM. Disjoint table partitions load their
        # own checkpoint spans and have independent delivery mailboxes.
        model.prepare_embedding_tables(descriptors=descriptors if catalog == model.embedding_catalog else None)
    finally:
        for descriptor in descriptors:
            os.close(descriptor)
    control.send("embedding_tables_ready")


def _peer(parent, snapshot, config, rank, rendezvous, connection, control, prepare, exporting, recording,
          extra_roots=(), initial_options=None, compile_gpus=None, snapshot_options=None):
    import flare_heliopause

    flare_heliopause.bind_parent_lifetime(parent)
    # Rank zero coordinates shutdown; a terminal interrupt must not end a peer mid-drain.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    try:
        from ignition import runtime_patches
        from .compile_pool import bind_compile_gpus
        from .core_snapshot import bind_export_options
        from .prepared_weights import PreparedCoreSource
        from .source_identity import source_roots as bind_source_roots

        runtime_patches.apply()
        _use_loopback()
        dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=len(config.devices),
                                timeout=_PREPARATION_TIMEOUT)
        recorder = storage = None
        if isinstance(snapshot, PreparedCoreSource):
            if snapshot_options is None:
                snapshot_scope = snapshot.open(rank=rank)
            else:
                open_rank = snapshot_options["open_rank"]
                load_ranks = snapshot_options["load_ranks"]
                load_payloads = snapshot_options["load_payloads"]
                target_rank = (
                    open_rank
                    if open_rank is not None
                    else (rank if load_ranks else None)
                )
                snapshot_scope = snapshot.open(
                    rank=target_rank,
                    load_payloads=load_payloads,
                    load_ranks=load_ranks,
                )
        else:
            snapshot_scope = contextlib.nullcontext(snapshot)
        with (bind_source_roots(extra_roots), bind_export_options(initial_options),
              bind_compile_gpus(compile_gpus),
              local_progress_pair(connection, _PREPARATION_TIMEOUT),
              snapshot_scope as rank_snapshot):
            if exporting:
                from .module_images import ModuleImages
                from .core_storage import CoreStorage
                import torch

                # Only an export needs module images; without one, a profiler may own CUPTI.
                recorder = ModuleImages() if recording else None
                with recorder if recording else contextlib.nullcontext():
                    torch.cuda.set_device(config.devices[rank])
                    storage = CoreStorage(rank=rank, world=len(config.devices), device=config.devices[rank])
                    with storage:
                        model = prepare(rank_snapshot, config, rank=rank, group=dist.group.WORLD, core_storage=storage)
            else:
                model = prepare(rank_snapshot, config, rank=rank, group=dist.group.WORLD)
        if getattr(config, "retain_graphs", False):
            model.export_manifest()
        else:
            model.manifest()
        control.send(model.memory_report)
        command = control.recv()
        if isinstance(command, tuple) and command[0] == "embedding_tables":
            _, catalog, count = command
            check_cuda_backing(storage)
            _receive_embedding_tables(control, model, catalog, count)
            command = control.recv()
        release_export = False
        if isinstance(command, tuple) and command[0] == "export":
            from .runtime_core import export_model

            if recorder is None:
                raise RuntimeError("export requires module images recorded during preparation")

            _, path, options, cache = command
            dist.barrier()
            storage.peer_storage.reset()
            dist.barrier()
            with bind_export_options(cache):
                core = export_model(model, recorder, storage, path, options=options, sources=True)
            control.send({"peer_memory": list(storage.peer_storage.owned.items()),
                          "memory_inventory": core.memory_inventory})
            command = control.recv()
            release_export = command == "release_export"
        if not release_export:
            control.close()
        if command == "serve":
            model.serve_rank(connection, rank=rank, world=len(config.devices))
        elif isinstance(command, tuple) and command[0] == "direct":
            from ignition.direct.executor import serve_peer

            check_cuda_backing(storage)
            serve_peer(model, connection, **command[1])
        elif command == "benchmark":
            from ignition.bench.executor import serve_peer

            check_cuda_backing(storage)
            serve_peer(model, connection)
        elif command != "close" and not release_export:
            raise RuntimeError("invalid prepared rank handoff")
        connection.close()
        model.close()
        if storage is not None:
            for region in storage.host_regions:
                region.close()
        if release_export:
            # A native free can fail during teardown without raising in close().
            check_cuda_backing(storage)
            control.send("export_released")
            if control.recv() != "close":
                raise RuntimeError("expected coordinated shutdown after export resource release")
            control.close()
        dist.destroy_process_group()
    except TuningComplete:
        control.send("tuning_complete")
        if control.recv() != "close":
            os._exit(1)
        control.close()
        connection.close()
        dist.destroy_process_group()
    except BaseException:  # noqa: BLE001 - Never unwind CUDA resources around a stranded collective.
        try:
            # Peer exit, not the traceback, notifies the supervisor of failure.
            _arm_fatal_exit()
            traceback.print_exc()
        finally:
            os._exit(1)
    # Explicit cleanup has drained rank work and released shared resources.
    # Process exit reclaims residual CUDA owners without interpreter finalization.
    os._exit(0)


class PreparedRankGroup:
    """Root model and owned peer processes through native coordinated shutdown."""

    def __init__(self, model, processes, connections, controls, supervisor, rendezvous, reports, *, progress=None):
        self.model, self.processes, self.connections, self.controls = model, processes, connections, controls
        self.supervisor, self.rendezvous = supervisor, rendezvous
        self.progress = progress
        self.memory_report = {"world_size": len(processes) + 1, "ranks": [model.memory_report, *reports]}
        self._started = self._closed = False

    def start_server(self, *, bind="127.0.0.1:8000", template_defaults=None, options=None):
        return self._start_native(lambda: self.model.start_server(bind=bind,
            template_defaults=template_defaults, peers=self.connections, options=options))

    def start_executor(self):
        """Attach shared RAM tables and hand every rank to the diagnostic native executor."""
        def start():
            executor = self.model.start_executor(peers=self.connections)
            self.model.runtime = executor
            return executor

        return self._start_native(start)

    def _check_start(self):
        if self._started or self._closed:
            raise RuntimeError("prepared rank group has already been consumed or closed")
        check_cuda_backing(getattr(self.model, "_core_storage", None))

    def _start_native(self, start):
        self._check_start()
        try:
            if self.model.embedding_catalog is not None:
                from multiprocessing.reduction import send_handle

                with phase(self.progress, "Load resident embedding tables") as stage:
                    tables = self.model.prepare_embedding_tables()
                    stage.update(f"{tables.nbytes / (1 << 30):.1f} GiB on rank zero; binding {len(self.processes)} peers")
                descriptors = tables.descriptors
                check_cuda_backing(getattr(self.model, "_core_storage", None))
                for control, process in zip(self.controls, self.processes, strict=True):
                    control.send(("embedding_tables", self.model.embedding_catalog, len(descriptors)))
                    for descriptor in descriptors:
                        send_handle(control, descriptor, process.pid)
                for control in self.controls:
                    if control.recv() != "embedding_tables_ready":
                        raise RuntimeError("rank did not confirm its resident embedding binding")
                check_cuda_backing(getattr(self.model, "_core_storage", None))
            for control in self.controls:
                control.send("serve")
                control.close()
            self._started = True
            server = start()
            for connection in self.connections:
                connection.close()
            return server
        except BaseException:  # noqa: BLE001 - Startup failure can strand peer collectives.
            _abort_group(self, "native rank-group startup failed")

    def start_direct(self, *, eager):
        """Hand every peer to Ignition's diagnostic step loop; returns the sockets that carry its steps.

        Rank zero then sends each step it decides over these sockets, and every
        rank executes the same steps in order. Rank zero sends the loop's stop
        message before closing the group.
        """
        return self._start_diagnostic(("direct", {"eager": eager}))

    def start_benchmark(self):
        """Hand every peer to restored CUDA graph measurements without native serving."""
        return self._start_diagnostic("benchmark")

    def _start_diagnostic(self, command):
        self._check_start()
        try:
            for control in self.controls:
                control.send(command)
                control.close()
            self._started = True
            return list(self.connections)
        except BaseException:
            _abort_group(self, "diagnostic rank-group startup failed")

    def close(self, *, after_export=False):
        if self._closed:
            return
        try:
            if after_export:
                # Peers stay under live-process supervision while every rank releases its graphs.
                for control in self.controls:
                    control.send("release_export")
                self.model.close()
                for control in self.controls:
                    if control.recv() != "export_released":
                        raise RuntimeError("peer did not confirm export resource release")
            self.supervisor.begin_shutdown(60000)
            if not self._started:
                for control in self.controls:
                    control.send("close")
                    control.close()
            if not after_export:
                self.model.close()
            dist.destroy_process_group()
            self.supervisor.finish_shutdown()
            for process in self.processes:
                process.join()
            for connection in self.connections:
                connection.close()
            self.rendezvous.cleanup()
            self._closed = True
        except BaseException:  # noqa: BLE001 - Failed drain requires process-level reclamation.
            if after_export:
                abort_export(self, "rank-group cleanup could not confirm export drain")
            _abort_group(self, "rank-group cleanup could not confirm drain")

    def __enter__(self):
        return self

    def manifest(self):
        return self.model.manifest()

    def __exit__(self, kind, value, traceback):
        self.close()


def prepare_group(snapshot, config, prepare, *, progress=None, core_storage=None, ranks=None, checkpoint=None,
                  rank_assignments=None):
    """Prepare every rank before returning a root-owned native handoff.

    This function owns the process's Gloo group and must run in the main thread.
    Peer failure or unconfirmed CUDA drain terminates this process and its peers.
    `ranks` is rank zero's rendezvous when every rank runs on its own host; its
    peers resolve `checkpoint` locally and, for export, prepare into their own core storage.
    `rank_assignments` supplies optional per-rank ``(config, prepare)`` pairs for multi-host
    heterogeneous deployments (forwarded to ``ranks.prepare``).
    """
    import flare_heliopause

    if ranks is not None:
        return ranks.prepare(snapshot, config, prepare, checkpoint=checkpoint, progress=progress,
                             core_storage=core_storage, rank_assignments=rank_assignments)
    if rank_assignments is not None:
        raise NotImplementedError("rank_assignments requires multi-host rendezvous (`ranks`)")

    if dist.is_initialized():
        raise RuntimeError("rank preparation requires exclusive ownership of the control group")
    from .compile_pool import bind_compile_gpus, current_compile_gpus
    from .core_snapshot import _OPTIONS
    from .module_images import ModuleImages
    from .prepared_weights import PreparedWeightImporter
    from .source_identity import current_source_roots

    if isinstance(snapshot, PreparedWeightImporter):
        snapshot._ensure_open()
        worker_snapshot = snapshot.source
        snapshot_options = {
            "open_rank": snapshot._open_rank,
            "load_payloads": snapshot._load_payloads,
            "load_ranks": snapshot._load_ranks,
        }
    else:
        worker_snapshot = snapshot
        snapshot_options = None
    extra_roots = current_source_roots()
    initial_options = _OPTIONS.get()
    config_compile_gpus = getattr(config, "compile_gpus", None)
    if config_compile_gpus is None:
        compile_gpus = current_compile_gpus() or None
    elif isinstance(config_compile_gpus, str):
        compile_gpus = config_compile_gpus
    else:
        compile_gpus = tuple(config_compile_gpus)
    recording = core_storage is not None and ModuleImages.current() is not None
    rendezvous = TemporaryDirectory(prefix="flare-ranks-")
    address = Path(rendezvous.name, "gloo").as_uri()
    context = mp.get_context("spawn")
    processes, connections, controls = [], [], []
    try:
        for rank in range(1, len(config.devices)):
            root, peer = socket.socketpair()
            connections.append(root)
            control, child_control = context.Pipe()
            controls.append(control)
            process = context.Process(target=_peer, args=(os.getpid(), worker_snapshot, config, rank,
                address, peer, child_control, prepare, core_storage is not None, recording,
                extra_roots, initial_options, compile_gpus, snapshot_options),
                name=f"flare-rank-{rank}")
            try:
                process.start()
            finally:
                peer.close()
                child_control.close()
            processes.append(process)
        supervisor = flare_heliopause.RankSupervisor([process.pid for process in processes])
    except BaseException:
        for process in processes:
            process.kill()
            process.join()
        for resource in (*connections, *controls):
            resource.close()
        rendezvous.cleanup()
        raise
    try:
        with phase(progress, "Connect tensor-parallel ranks"):
            _use_loopback()
            dist.init_process_group("gloo", init_method=address, rank=0, world_size=len(config.devices),
                                    timeout=_PREPARATION_TIMEOUT)
        with bind_compile_gpus(compile_gpus), local_progress_pair(connections[0] if connections else None, _PREPARATION_TIMEOUT):
            model = prepare(snapshot, config, rank=0, group=dist.group.WORLD, progress=progress,
                            **({} if core_storage is None else {"core_storage": core_storage}))
        if getattr(config, "retain_graphs", False):
            model.export_manifest()
        else:
            model.manifest()
        with phase(progress, "Wait for tensor-parallel ranks", total=len(controls)) as stage:
            reports = []
            for control in controls:
                reports.append(control.recv())
                stage.update(advance=1)
        return PreparedRankGroup(model, processes, connections, controls, supervisor, rendezvous, reports,
                                 progress=progress)
    except TuningComplete:
        supervisor.begin_shutdown(60000)
        for control in controls:
            if control.recv() != "tuning_complete":
                supervisor.abort("tuning replica did not confirm completion")
            control.send("close")
            control.close()
        dist.destroy_process_group()
        supervisor.finish_shutdown()
        for process in processes:
            process.join()
        for connection in connections:
            connection.close()
        rendezvous.cleanup()
        raise
    except BaseException:  # noqa: BLE001 - Preparation interruption must terminate every rank.
        traceback.print_exc()
        supervisor.abort("tensor-parallel preparation failed")
