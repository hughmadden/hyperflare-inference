#!/usr/bin/env python3
"""Check bounded Helios ownership, accounting, and rank protocols against Rust."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import threading


MODEL = Path(__file__).resolve().parent
ROOT = MODEL.parent.parent
PRINT_LOCK = threading.Lock()
TEST = "scheduler::lifecycle_tests::scheduler_matches_lifecycle_model"
RANK_TEST = "execution::threaded::protocol_tests::rank_coordinator_matches_model"
DISPATCH_RING_TEST = "execution::threaded::tests::dispatch_ring_matches_model_edges"
DISPATCH_RING_SUITE = "execution::threaded::tests::"
CHECKS = [("Lifecycle", TEST, "LIFECYCLE_EDGE ", 14),
          ("RankProtocol", RANK_TEST, "RANK_EDGE ", 15),
          ("DispatchRing", DISPATCH_RING_TEST, "DISPATCH_RING_EDGE ", 18),
          ("OffloadTransfer", "offload::transfer::lifecycle_tests::offload_transfers_match_model",
           "OFFLOAD_EDGE ", 16),
          ("CacheOwnership", "cache::lifecycle_tests::bounded_cache_ownership_matches_tla",
           "CACHE_OWNERSHIP_EDGE ", 29),
          ("Speculation", "scheduler::speculative_lifecycle_tests::scheduler_matches_speculative_accounting_model",
           "SPECULATION_EDGE ", 6),
          ("ResponseLifecycle", "server::runtime::phase_tests::response_lifecycle_tests::native_responses_match_lifecycle_model",
           "RESPONSE_EDGE ", 28),
          ("CheckpointReservation", "scheduler::checkpoint_lifecycle_tests::",
           "CHECKPOINT_RESERVATION_EDGE ", 16),
          ("AsyncTransfer", "async_transfer::lifecycle_tests::async_transfer_scheduler_matches_lifecycle_model",
           "ASYNC_TRANSFER_EDGE ", 16)]
MODELS = [check[0] for check in CHECKS] + ["RankDispatch"]


def emit(lines):
    if not lines:
        return
    with PRINT_LOCK:
        for line in lines:
            print(line, flush=True)


def run(command, *, cwd=ROOT, quiet=False):
    result = subprocess.run(command, cwd=cwd, text=True, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, timeout=300)
    if not quiet or result.returncode != 0:
        lines = [line for line in result.stdout.splitlines()
                 if not any(line.startswith(check[2]) for check in CHECKS)]
        emit(lines)
    result.check_returncode()
    return result.stdout


def link_or_copy(src: Path, dst: Path):
    try:
        os.symlink(src, dst)
    except OSError:
        shutil.copyfile(src, dst)


def build_test_binary(cargo):
    result = subprocess.run(cargo + ["--no-run", "--message-format=json"], cwd=ROOT,
                            text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=600)
    if result.stderr:
        emit(result.stderr.splitlines())
    result.check_returncode()
    executable = None
    for line in result.stdout.splitlines():
        try:
            message = json.loads(line)
        except json.JSONDecodeError:
            continue
        if (message.get("reason") == "compiler-artifact"
                and message.get("profile", {}).get("test")
                and message.get("executable")):
            executable = Path(message["executable"])
    if executable is None:
        raise RuntimeError("cargo test --no-run produced no helios test executable")
    return executable


def tla(value):
    if isinstance(value, list):
        return "<<" + ", ".join(map(tla, value)) + ">>"
    if type(value) is not int:
        raise ValueError(f"unexpected lifecycle value {value!r}")
    return str(value)


def parse_observations(output, module, prefix, width):
    edges = [json.loads(line.removeprefix(prefix))
             for line in output.splitlines() if line.startswith(prefix)]
    if not edges:
        raise RuntimeError(f"{module} test produced no transitions")
    for before, action, after in edges:
        if len(before) != width or len(action) != 3 or len(after) != width:
            raise ValueError(f"invalid {module} projection geometry")
    return edges


def run_observed_batch(batch_dir, module_tla, observed_cfg, chunk, java, jar, module, *, quiet=True):
    batch_dir.mkdir(parents=True, exist_ok=True)
    try:
        link_or_copy(module_tla, batch_dir / f"{module}.tla")
        cases = ",\n".join(tla(edge) for edge in chunk)
        (batch_dir / "Observed.tla").write_text(
            "---------------- MODULE Observed ----------------\n"
            f"EXTENDS {module}\nVARIABLE edgeIndex, observed, side\n"
            f"Edges == <<\n{cases}\n>>\n"
            "ObservedInit == /\\ edgeIndex = 1\n"
            "                /\\ observed = Edges[1]\n"
            "                /\\ side = 0\n"
            "                /\\ state = ObservedState(Edges[1][1])\n"
            "ObservedNext == IF side = 0\n"
            "                THEN /\\ side' = 1\n"
            "                     /\\ edgeIndex' = edgeIndex\n"
            "                     /\\ observed' = observed\n"
            "                     /\\ state' = ObservedState(observed[3])\n"
            "                ELSE IF edgeIndex < Len(Edges)\n"
            "                     THEN /\\ side' = 0\n"
            "                          /\\ edgeIndex' = edgeIndex + 1\n"
            "                          /\\ observed' = Edges[edgeIndex + 1]\n"
            "                          /\\ state' = ObservedState(Edges[edgeIndex + 1][1])\n"
            "                     ELSE UNCHANGED <<state, edgeIndex, observed, side>>\n"
            "Corresponds == AllowedEdge(observed)\n"
            "ObservedSpec == ObservedInit /\\ [][ObservedNext]_<<state, edgeIndex, observed, side>>\n"
            "=================================================\n"
        )
        (batch_dir / "Observed.cfg").write_text(observed_cfg)
        run(tlc(java, jar, batch_dir, "Observed", xmx="512m"), cwd=batch_dir, quiet=quiet)
    finally:
        shutil.rmtree(batch_dir, ignore_errors=True)


def check_observations(output, directory, java, jar, module, prefix, width, *, jobs=1):
    edges = parse_observations(output, module, prefix, width)
    cfg = (MODEL / f"{module}.cfg").read_text()
    if "SPECIFICATION Spec" not in cfg:
        raise RuntimeError(f"unexpected SPECIFICATION line in {module}.cfg")
    observed_cfg = (
        cfg.replace("SPECIFICATION Spec", "SPECIFICATION ObservedSpec", 1).rstrip()
        + "\nINVARIANT Corresponds\n"
    )
    module_tla = directory / f"{module}.tla"
    chunks = [edges[offset:offset + 2000] for offset in range(0, len(edges), 2000)]
    if jobs <= 1 or len(chunks) == 1:
        for batch_index, chunk in enumerate(chunks):
            run_observed_batch(
                directory / f"obs-{module}-{batch_index}",
                module_tla,
                observed_cfg,
                chunk,
                java,
                jar,
                module,
            )
    else:
        with ThreadPoolExecutor(max_workers=jobs) as pool:
            futures = [
                pool.submit(
                    run_observed_batch,
                    directory / f"obs-{module}-{batch_index}",
                    module_tla,
                    observed_cfg,
                    chunk,
                    java,
                    jar,
                    module,
                )
                for batch_index, chunk in enumerate(chunks)
            ]
            for future in as_completed(futures):
                future.result()
    emit([f"Checked {len(edges)} observed Rust transitions against {module}.tla"])


def run_observed_checks(test_bin, directory, java, jar, jobs):
    def run_rust(check):
        module, test, prefix, width = check
        exact = ["--exact"] if test == TEST else []
        output = run([str(test_bin), test] + exact + ["--nocapture"])
        return module, parse_observations(output, module, prefix, width)

    collected = []
    with ThreadPoolExecutor(max_workers=min(jobs, len(CHECKS))) as pool:
        futures = [pool.submit(run_rust, check) for check in CHECKS]
        for future in futures:
            collected.append(future.result())

    batch_tasks = []
    edge_counts = {}
    for module, edges in collected:
        edge_counts[module] = len(edges)
        cfg = (MODEL / f"{module}.cfg").read_text()
        if "SPECIFICATION Spec" not in cfg:
            raise RuntimeError(f"unexpected SPECIFICATION line in {module}.cfg")
        observed_cfg = (
            cfg.replace("SPECIFICATION Spec", "SPECIFICATION ObservedSpec", 1).rstrip()
            + "\nINVARIANT Corresponds\n"
        )
        module_tla = directory / f"{module}.tla"
        for batch_index, offset in enumerate(range(0, len(edges), 2000)):
            batch_tasks.append((
                directory / f"obs-{module}-{batch_index}",
                module_tla,
                observed_cfg,
                edges[offset:offset + 2000],
                module,
            ))

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        futures = [
            pool.submit(
                run_observed_batch,
                batch_dir,
                module_tla,
                observed_cfg,
                chunk,
                java,
                jar,
                module,
            )
            for batch_dir, module_tla, observed_cfg, chunk, module in batch_tasks
        ]
        for future in as_completed(futures):
            future.result()
    for module, count in edge_counts.items():
        emit([f"Checked {count} observed Rust transitions against {module}.tla"])


def tlc(java, jar, directory, module, config=None, *, xmx="1g"):
    config = config or f"{module}.cfg"
    stem = Path(config).stem
    tmp_dir = directory / f"tmp-{stem}"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    return [java, "-XX:+UseParallelGC", f"-Xmx{xmx}", f"-Djava.io.tmpdir={tmp_dir}",
            "-cp", str(jar), "tlc2.TLC",
            "-workers", "1", "-metadir", str(directory / f"states-{stem}"),
            "-config", config, f"{module}.tla"]


def check_mutations(cargo, source, test, mutations):
    original = source.read_text()
    try:
        for name, needle, replacement, expected in mutations:
            if original.count(needle) != 1:
                raise RuntimeError(f"update the {name} mutation for {source}")
            source.write_text(original.replace(needle, replacement, 1))
            try:
                run(cargo + [test, "--"] + (["--exact"] if test == TEST else []))
            except subprocess.CalledProcessError as failure:
                if expected not in failure.output:
                    raise RuntimeError(f"{name} failed for an unexpected reason") from failure
                emit([f"Detected Rust mutation: {name}"])
            else:
                raise RuntimeError(f"lifecycle verification missed the {name} mutation")
            finally:
                source.write_text(original)
    finally:
        source.write_text(original)


def check_model_mutation(directory, java, jar, module, needle, replacement, invariant, index):
    mut_dir = directory / f"mut-{index}-{module}"
    mut_dir.mkdir(parents=True, exist_ok=True)
    try:
        original = (directory / f"{module}.tla").read_text()
        if original.count(needle) != 1:
            raise RuntimeError(f"update the {invariant} mutation for {module}")
        (mut_dir / f"{module}.tla").write_text(original.replace(needle, replacement, 1))
        link_or_copy(directory / f"{module}.cfg", mut_dir / f"{module}.cfg")
        try:
            run(tlc(java, jar, mut_dir, module), cwd=mut_dir, quiet=True)
        except subprocess.CalledProcessError as failure:
            if f"Invariant {invariant} is violated" not in failure.output:
                raise RuntimeError("model mutation failed for an unexpected reason") from failure
            emit([f"Detected TLA+ mutation: {invariant}"])
        else:
            raise RuntimeError(f"model missed {invariant} mutation")
    finally:
        shutil.rmtree(mut_dir, ignore_errors=True)


def main():
    default_jobs = min(os.cpu_count() or 1, 32)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--java", default="java", help="Java 11 or later executable")
    parser.add_argument("--tlc-jar", required=True, type=Path,
                        help="path to the TLA+ tools 1.7.4 tla2tools.jar")
    parser.add_argument("--target-dir", type=Path,
                        help="Cargo build directory, isolated from other worktrees")
    parser.add_argument("--jobs", "-j", type=int, default=default_jobs,
                        help=f"parallel TLC and Rust test workers (default: {default_jobs})")
    parser.add_argument("--mutations", action="store_true",
                        help="temporarily break covered Rust guards and require detection; use an idle worktree")
    args = parser.parse_args()
    if args.jobs < 1:
        raise ValueError("--jobs must be at least 1")
    jar = args.tlc_jar.resolve(strict=True)
    with tempfile.TemporaryDirectory(prefix="helios-lifecycle-") as scratch:
        directory = Path(scratch)
        for filename in [f"{module}.{suffix}" for module in MODELS
                         for suffix in ["tla", "cfg"]]:
            shutil.copyfile(MODEL / filename, directory / filename)
        shutil.copyfile(MODEL / "Speculation16.cfg", directory / "Speculation16.cfg")
        model_runs = [(module, None) for module in MODELS] + [("Speculation", "Speculation16.cfg")]
        with ThreadPoolExecutor(max_workers=min(args.jobs, len(model_runs))) as pool:
            futures = [
                pool.submit(run, tlc(args.java, jar, directory, module, config), cwd=directory)
                for module, config in model_runs
            ]
            for future in as_completed(futures):
                future.result()
        cargo = ["cargo", "test", "--locked", "--manifest-path", "helios/Cargo.toml", "--lib",
                 "--features", "server"]
        if args.target_dir:
            cargo.extend(["--target-dir", str(args.target_dir.resolve())])
        test_bin = build_test_binary(cargo)
        run_observed_checks(test_bin, directory, args.java, jar, args.jobs)
        aux_tests = [
            "cache::lifecycle_tests::reclaimable_projection_matches_eviction_with_pins",
            "scheduler::speculative_lifecycle_tests::packed_two_lane_completions_validate_atomically_for_bounded_geometry",
            "scheduler::speculative_lifecycle_tests::terminal_noop_and_cancel_preserve_queued_speculative_storage",
            "scheduler::cache_memory::tests::all_two_snapshot_alias_layouts_preserve_page_ownership_and_reservation_budget",
            "scheduler::cache_memory::tests::retain_snapshot_preserves_in_flight_and_protected_checkpoints_on_early_finish_and_preempt",
            "scheduler::cache_memory::tests::retain_snapshot_skips_in_flight_older_victim_and_evicts_only_reclaimable_row",
            "scheduler::cache_memory::tests::retain_snapshot_preserves_checkpoints_when_aliased_pages_are_held_by_live_kv",
            "execution::threaded::tests::poll_peer_acks_reports_peer_exit_even_when_all_acks_reached_target",
            "execution::threaded::tests::coordinate_step_aborts_before_commit_when_peer_exits_after_acks_or_during_local_validate",
            "server::runtime::phase_tests::unread_responses_finish_and_release_model_resources_but_retain_admission_capacity",
            "server::runtime::phase_tests::unread_response_keeps_its_budget_through_a_reasoning_continuation",
            "server::runtime::phase_tests::response_lifecycle_tests::terminal_stream_frames_retain_http_admission_after_native_retirement",
        ]
        def run_aux(test):
            output = run([str(test_bin), test, "--exact"])
            if "1 passed; 0 failed" not in output:
                raise RuntimeError(f"{test} did not execute successfully")
        with ThreadPoolExecutor(max_workers=min(args.jobs, len(aux_tests))) as pool:
            futures = [pool.submit(run_aux, test) for test in aux_tests]
            for future in as_completed(futures):
                future.result()
        if args.mutations:
            model_mutations = [
                ("Lifecycle", "!.phase[slot] = IF waiting THEN Retiring ELSE Free",
                 "!.phase[slot] = Free", "QueuedReferencesRetainOwnership"),
                ("RankProtocol", "before.queue[i].ready = Peers",
                 "before.queue[i].ready # {}", "CommitRequiresEveryPeer"),
                ("RankProtocol", "Head(before.queue).done = Ranks",
                 "0 \\in Head(before.queue).done", "RemovalRequiresEveryRank"),
                ("RankDispatch", "!.failed = TRUE]", "!.failed = TRUE, !.released = TRUE]",
                 "FailureRetainsOwnership"),
                ("DispatchRing",
                 "    IF s.decisionEpoch >= e THEN (IF s.decisionCommit THEN \"Commit\" ELSE \"Cancel\")\n"
                 "    ELSE IF s.drain THEN \"Drain\"",
                 "    IF s.drain THEN \"Drain\"\n"
                 "    ELSE IF s.decisionEpoch >= e THEN (IF s.decisionCommit THEN \"Commit\" ELSE \"Cancel\")",
                 "NoStrandedCollective"),
                ("DispatchRing",
                 "PeerFinishDrain(before, after, p) ==\n"
                 "    /\\ before.peerPhase[p] = \"Draining\"\n"
                 "    /\\ before.peerInFlight[p] = {}",
                 "PeerFinishDrain(before, after, p) ==\n"
                 "    /\\ before.peerPhase[p] = \"Draining\"",
                 "NoAbandonedInFlightWork"),
                ("DispatchRing",
                 "CoordCommit(before, after) ==\n"
                 "    /\\ before.coordPhase = \"WaitingReady\"\n"
                 "    /\\ ~before.peerExited\n"
                 "    /\\ \\A p \\in Peers : before.peerAck[p] >= 2 * before.coordEpoch",
                 "CoordCommit(before, after) ==\n"
                 "    /\\ before.coordPhase = \"WaitingReady\"\n"
                 "    /\\ ~before.peerExited\n"
                 "    /\\ \\E p \\in Peers : before.peerAck[p] >= 2 * before.coordEpoch",
                 "CommitRequiresEveryPeer"),
                ("DispatchRing",
                 "        !.decisionEpoch = before.coordEpoch,\n"
                 "        !.decisionCommit = TRUE,\n"
                 "        !.coordPhase = \"LaunchingLocal\",",
                 "        !.decisionEpoch = before.decisionEpoch,\n"
                 "        !.decisionCommit = before.decisionCommit,\n"
                 "        !.coordPhase = \"LaunchingLocal\",",
                 "CommitBeforeLocalLaunch"),
                ("CacheOwnership", "!.nodes[child][6] = Max(U(before, child), Max(U(before, n), R(before, n)))]",
                 "!.nodes[child][6] = U(before, child)]", "InheritedLastUse"),
                ("Speculation", "Advance(st, ceiling) == Min(ceiling, Geometry(st)[7])",
                 "Advance(st, ceiling) == ceiling", "PendingUsesPhysicalCapacity"),
                ("ResponseLifecycle", "rows[r].group = group /\\ Owned(rows[r])",
                 "rows[r].group = group /\\ rows[r].producer = 1", "AdmissionRetained"),
                ("CheckpointReservation", "before.rows[row].phase = Copying\n"
                 "    /\\ before.rows[row].fence <= before.completed",
                 "before.rows[row].phase = Copying", "OutstandingUseRetainsRow"),
                ("CheckpointReservation", "    /\\ IF row = 0 THEN after = before\n"
                 "       ELSE /\\ request \\notin before.deferred",
                 "    /\\ IF row = 0 THEN after = before\n"
                 "       ELSE /\\ TRUE", "DeferredHasNoReadyCapture"),
                ("AsyncTransfer",
                 "FinishDrainOk(before, after) ==\n"
                 "    /\\ before.phase = DRAINING\n"
                 "    /\\ before.inDemIo = 0 /\\ before.inBgIo = 0\n"
                 "    /\\ before.inDemDma = 0 /\\ before.inBgDma = 0",
                 "FinishDrainOk(before, after) ==\n"
                 "    /\\ before.phase = DRAINING",
                 "StoppedHasZeroInflight"),
                ("AsyncTransfer",
                 "    /\\ \\E isBg \\in BOOLEAN, hasBounce \\in 0..1 :\n"
                 "          /\\ (~isBg \\/ before.inBgDma < MaxBgDma)",
                 "    /\\ \\E isBg \\in BOOLEAN, hasBounce \\in 0..1 :\n"
                 "          /\\ TRUE",
                 "BoundedHardwareDepth"),
                ("AsyncTransfer",
                 "             !.bQDma = 0,\n"
                 "             !.freeBounce = @ + before.bQDma])",
                 "             !.bQDma = 0,\n"
                 "             !.freeBounce = @])",
                 "BounceSlotConservation"),
                ("AsyncTransfer",
                 "MarkDmaFaulted(before, after) ==\n"
                 "    /\\ before.phase \\in {RUNNING, DRAINING}\n"
                 "    /\\ before.faultedDma < before.inDemDma + before.inBgDma\n"
                 "    /\\ \\E hwSignaled \\in 0..1 :\n"
                 "          after = WithRelease([before EXCEPT\n"
                 "                !.faultedDma = @ + 1,\n"
                 "                !.hwSignaledFaulted = @ + hwSignaled])",
                 "MarkDmaFaulted(before, after) ==\n"
                 "    /\\ before.phase \\in {RUNNING, DRAINING}\n"
                 "    /\\ before.faultedDma < before.inDemDma + before.inBgDma\n"
                 "    /\\ \\E hwSignaled \\in 0..1 :\n"
                 "          after = WithRelease([before EXCEPT\n"
                 "                !.faultedDma = @ + 1,\n"
                 "                !.hwSignaledFaulted = @ + hwSignaled,\n"
                 "                !.inDemDma = 0, !.inBgDma = 0])",
                 "FaultedDmaRetainsOwnership"),
                ("AsyncTransfer",
                 "FlushIo(before, after) ==\n"
                 "    /\\ before.phase \\in {RUNNING, DRAINING}\n"
                 "    /\\ before.unflushedIo > 0\n"
                 "    /\\ \\E flushed \\in 1..before.unflushedIo :\n"
                 "          after = WithRelease([before EXCEPT !.unflushedIo = @ - flushed])",
                 "FlushIo(before, after) ==\n"
                 "    /\\ before.phase \\in {RUNNING, DRAINING}\n"
                 "    /\\ before.unflushedIo > 0\n"
                 "    /\\ after = WithRelease([before EXCEPT !.unflushedIo = @ + 1])",
                 "UnflushedIoBounded"),
                ("AsyncTransfer",
                 "                !.faultedDma = @ - wasFaulted,\n"
                 "                !.hwSignaledFaulted = @ - wasHwSignaled])",
                 "                !.faultedDma = @ - wasFaulted,\n"
                 "                !.hwSignaledFaulted = @])",
                 "HwSignaledFaultedSafe"),
            ]
            with ThreadPoolExecutor(max_workers=min(args.jobs, len(model_mutations))) as pool:
                futures = [
                    pool.submit(
                        check_model_mutation,
                        directory,
                        args.java,
                        jar,
                        module,
                        needle,
                        replacement,
                        invariant,
                        index,
                    )
                    for index, (module, needle, replacement, invariant) in enumerate(model_mutations)
                ]
                for future in as_completed(futures):
                    future.result()
            check_mutations(cargo, ROOT / "helios/src/scheduler.rs", TEST, [
                ("premature retirement", "through: request.last_use,", "through: self.completed,",
                 "cancel released a slot referenced by queued work"),
                ("stale generation", "if record.generation != lane.request.generation as i64\n"
                 "                || record.submission_sequence != fence.0 as i64",
                 "if record.submission_sequence != fence.0 as i64",
                 "stale generation completion accepted"),
                ("unconfirmed drain", "if !shutdown.drained {", "if false {",
                 "unconfirmed drain accepted resource release"),
            ])
            check_mutations(cargo, ROOT / "helios/src/execution/threaded/protocol.rs", RANK_TEST, [
                ("partial readiness", "frame.ready().iter().all(|ready| *ready)",
                 "frame.ready().iter().any(|ready| *ready)", "commit must wait for every peer readiness"),
                ("partial completion", "frame.completions().iter().all(Option::is_some)",
                 "frame.completions().iter().any(Option::is_some)",
                 "publish must wait for every rank completion at the queue front"),
                ("ignored dispatch failure", "send(peer)?;",
                 "let _ = send(peer);",
                 "partial commit dispatch must report disconnected peer"),
                ("parallel local submit before peer commit",
                 "    dispatch_commit(peers, send)?;\n    local_submit()",
                 "    local_submit()?;\n    dispatch_commit(peers, send)",
                 "parallel commit must be dispatched to every peer before local CUDA submission"),
            ])
            check_mutations(cargo, ROOT / "helios/src/execution/threaded.rs", DISPATCH_RING_SUITE, [
                ("drain before commit decision",
                 "        let value = self.decision.0.load(Ordering::Acquire);\n"
                 "        if (value >> 1) >= epoch {\n"
                 "            return Some(if (value & 1) != 0 {\n"
                 "                DecisionEvent::Commit\n"
                 "            } else {\n"
                 "                DecisionEvent::Cancel\n"
                 "            });\n"
                 "        }\n"
                 "        if self.drain.0.load(Ordering::SeqCst) {",
                 "        if self.drain.0.load(Ordering::SeqCst) {\n"
                 "            return Some(DecisionEvent::Drain);\n"
                 "        }\n"
                 "        let value = self.decision.0.load(Ordering::Acquire);\n"
                 "        if (value >> 1) >= epoch {\n"
                 "            return Some(if (value & 1) != 0 {\n"
                 "                DecisionEvent::Commit\n"
                 "            } else {\n"
                 "                DecisionEvent::Cancel\n"
                 "            });\n"
                 "        }\n"
                 "        if false {",
                 "committed step must be observed before drain"),
                ("abandon in-flight work on drain",
                 "    while outstanding(state) != 0 {",
                 "    if outstanding(state) != 0 {\n"
                 "        return Err(invalid(\"rank drain arrived with outstanding frames\"));\n"
                 "    }\n"
                 "    while false {",
                 "surviving peer must drain in-flight work before closing"),
                ("partial dispatch-ring readiness",
                 "if (0..peer_count).all(|index| self.peer_ack[index].0.load(Ordering::Acquire) >= target) {",
                 "if (0..peer_count).any(|index| self.peer_ack[index].0.load(Ordering::Acquire) >= target) {",
                 "commit must wait for every peer readiness"),
                ("peer exit checked after peer acks",
                 "        if self.peer_exited() {\n"
                 "            return Some(Err(WaitPeersError::PeerExited));\n"
                 "        }\n"
                 "        if (0..peer_count).all(|index| self.peer_ack[index].0.load(Ordering::Acquire) >= target) {\n"
                 "            if self.peer_exited() {\n"
                 "                return Some(Err(WaitPeersError::PeerExited));\n"
                 "            }\n"
                 "            return Some(Ok(()));\n"
                 "        }",
                 "        if (0..peer_count).all(|index| self.peer_ack[index].0.load(Ordering::Acquire) >= target) {\n"
                 "            return Some(Ok(()));\n"
                 "        }",
                 "peer exit must fail readiness polling even when all peers already acked"),
                ("commit without re-checking peer exit",
                 "        Ok(Some(local_fence)) if local_fence == fence => {\n"
                 "            if ring.peer_exited() {\n"
                 "                ring.request_drain();\n"
                 "                return Err(on_peer_exit());\n"
                 "            }",
                 "        Ok(Some(local_fence)) if local_fence == fence => {",
                 "coordinate_step must re-check peer_exited before publishing Commit"),
                ("local submit before peer commit",
                 "            ring.commit(epoch);\n"
                 "            *next_epoch += 1;\n"
                 "            match local_submit(local) {\n"
                 "                Ok(Some(submitted)) if submitted == fence => Ok(Some(fence)),",
                 "            match local_submit(local) {\n"
                 "                Ok(Some(submitted)) if submitted == fence => {\n"
                 "                    ring.commit(epoch);\n"
                 "                    *next_epoch += 1;\n"
                 "                    Ok(Some(fence))\n"
                 "                }",
                 "peer commit must be published before local CUDA submission"),
            ])
            check_mutations(cargo, ROOT / "helios/src/cache.rs", CHECKS[4][1], [
                ("lost inherited fence", "child.last_use = child.last_use.max(node.last_use).max(node.ready_after);",
                 "child.last_use = child.last_use;", "compaction lost inherited last-use fence"),
            ])
            check_mutations(cargo, ROOT / "helios/src/cache.rs", CHECKS[7][1], [
                ("unbounded endpoint leaf eviction",
                 """                        let tokens = if role_preserving
                            || (node.child_count == 0
                                && node.role == RetentionRole::Endpoint
                                && node.parent.is_some())
                        {
                            0
                        } else {
                            self.age_discounted_protected_tokens(node, rank)
                        };""",
                 "                        let tokens = 0;",
                 "short terminal endpoint must not evict a larger protected anchor leaf"),
            ])
            check_mutations(cargo, ROOT / "helios/src/scheduler/checkpoints.rs", CHECKS[7][1], [
                ("deferred prefill terminal capture bypass",
                 "        if request.deferred_prefill {\n            return Ok(None);\n        }",
                 "        if false {\n            return Ok(None);\n        }",
                 "deferred prefill must refuse terminal capture"),
            ])
            check_mutations(cargo, ROOT / "helios/src/scheduler.rs", CHECKS[7][1], [
                ("deferred prefill small cut bypass",
                 "        if self.terminal_prefill_catalog.binary_search(&capacity).is_err() {\n"
                 "            return if request.deferred_prefill {\n"
                 "                GraphKind::TerminalPrefill\n"
                 "            } else {\n"
                 "                GraphKind::Prefill\n"
                 "            };\n"
                 "        }\n"
                 "        if needs_terminal {\n"
                 "            GraphKind::TerminalPrefill\n"
                 "        } else {\n"
                 "            GraphKind::Prefill\n"
                 "        }\n"
                 "    }\n\n"
                 "    pub(super) fn prefill_requires_terminal_completion(\n"
                 "        &self,\n"
                 "        request: &LiveRequest,\n"
                 "        cut: Option<usize>,\n"
                 "    ) -> bool {\n"
                 "        self.prefill_requires_terminal_completion_from(request, Self::prefill_cursor(request), cut)\n"
                 "    }\n\n"
                 "    pub(super) fn prefill_requires_terminal_completion_from(\n"
                 "        &self,\n"
                 "        request: &LiveRequest,\n"
                 "        start: usize,\n"
                 "        cut: Option<usize>,\n"
                 "    ) -> bool {\n"
                 "        if request.prompt_logprobs || self.terminal_prefill_catalog.is_empty() {\n"
                 "            return false;\n"
                 "        }\n"
                 "        let next_stop = cut\n"
                 "            .unwrap_or(request.prompt_tokens)\n"
                 "            .min(request.prefill_limit())\n"
                 "            .min(request.prompt_tokens);\n"
                 "        let remaining = next_stop.saturating_sub(start);\n"
                 "        if remaining == 0 {\n"
                 "            return false;\n"
                 "        }\n"
                 "        if request.deferred_prefill {\n"
                 "            let Some(&max_terminal) = self.terminal_prefill_catalog.last() else {\n"
                 "                return false;\n"
                 "            };\n"
                 "            return self.prefill_work_from(request, start, max_terminal, cut) >= remaining;\n"
                 "        }",
                 "        if self.terminal_prefill_catalog.binary_search(&capacity).is_err() {\n"
                 "            return GraphKind::Prefill;\n"
                 "        }\n"
                 "        if needs_terminal {\n"
                 "            GraphKind::TerminalPrefill\n"
                 "        } else {\n"
                 "            GraphKind::Prefill\n"
                 "        }\n"
                 "    }\n\n"
                 "    pub(super) fn prefill_requires_terminal_completion(\n"
                 "        &self,\n"
                 "        request: &LiveRequest,\n"
                 "        cut: Option<usize>,\n"
                 "    ) -> bool {\n"
                 "        self.prefill_requires_terminal_completion_from(request, Self::prefill_cursor(request), cut)\n"
                 "    }\n\n"
                 "    pub(super) fn prefill_requires_terminal_completion_from(\n"
                 "        &self,\n"
                 "        request: &LiveRequest,\n"
                 "        start: usize,\n"
                 "        cut: Option<usize>,\n"
                 "    ) -> bool {\n"
                 "        if request.prompt_logprobs || self.terminal_prefill_catalog.is_empty() {\n"
                 "            return false;\n"
                 "        }\n"
                 "        let next_stop = cut\n"
                 "            .unwrap_or(request.prompt_tokens)\n"
                 "            .min(request.prefill_limit())\n"
                 "            .min(request.prompt_tokens);\n"
                 "        let remaining = next_stop.saturating_sub(start);\n"
                 "        if remaining == 0 {\n"
                 "            return false;\n"
                 "        }",
                 "deferred prefill must schedule TerminalPrefill before capturing a boundary checkpoint"),
            ])
            check_mutations(
                cargo,
                ROOT / "helios/src/scheduler/cache_memory.rs",
                "scheduler::cache_memory::tests::retain_snapshot_preserves_in_flight_and_protected_checkpoints_on_early_finish_and_preempt",
                [
                    ("immediate=false retain_snapshot eviction loop",
                     "        let Some(quote) = self.quote_snapshots_with_budget(1, 0, rank, protected_token_budget)\n"
                     "        else {\n"
                     "            return Ok(None);\n"
                     "        };\n"
                     "        Ok(self\n"
                     "            .apply_snapshot_quote(&quote)?\n"
                     "            .and_then(|rows| rows.first().copied()))",
                     "        loop {\n"
                     "            if let Some(id) = self.reserve_snapshot(0) {\n"
                     "                return Ok(Some(id));\n"
                     "            }\n"
                     "            let evicted = self.evict(EvictionTarget { pages: 0, snapshots: 1 });\n"
                     "            let update = self.cache.advance_completed(self.completed)?;\n"
                     "            self.apply_completion(update);\n"
                     "            if evicted.retired.is_empty() {\n"
                     "                return Ok(None);\n"
                     "            }\n"
                     "        }",
                     "in-flight checkpoints must not be evicted to retain a terminal snapshot"),
                ],
            )
            # Confirm Observed.tla + AllowedEdge reject a DispatchRing edge that trips a sticky safety flag.
            bad_edge = (
                "DISPATCH_RING_EDGE "
                "[[2, 1, 1, 0, 0, 0, 3, 1, 1, 3, 1, 2, 0, 0, 2, 2, 1, 0], "
                "[1, 3, 0], "
                "[3, 1, 1, 0, 0, 1, 3, 1, 1, 3, 1, 2, 0, 0, 2, 2, 1, 1]]\n"
            )
            try:
                check_observations(bad_edge, directory, args.java, jar, "DispatchRing", "DISPATCH_RING_EDGE ", 18)
            except subprocess.CalledProcessError as failure:
                if "Invariant SlotReuseSafe is violated" not in failure.output and "Invariant Corresponds is violated" not in failure.output:
                    raise RuntimeError("observed-edge safety check failed for an unexpected reason") from failure
                print("Detected observed-edge safety violation: DispatchRing SlotReuseSafe", flush=True)
            else:
                raise RuntimeError("Observed.tla / AllowedEdge missed DispatchRing SlotReuseSafe violation")
            check_mutations(cargo, ROOT / "helios/src/offload/transfer.rs", CHECKS[3][1], [
                ("premature transfer aggregation", "if pending.remaining > 0 {", "if pending.remaining > 1 {",
                 "accepted rank replies must retain pending ownership until the final reply"),
            ])
            check_mutations(cargo, ROOT / "helios/src/server/runtime.rs", CHECKS[6][1], [
                ("unread response admission", "_capacity: Some(capacity.clone()),\n                admission: admitted,",
                 "_capacity: None,\n                admission: admitted,",
                 "retained output lost its admission reservation"),
                ("unfinished producer admission", "_capacity: Some(capacity.clone()),\n                arrival_ns:",
                 "_capacity: None,\n                arrival_ns:",
                 "retained output lost its admission reservation"),
                ("generation group admission", ".try_acquire_many_owned(count)",
                 ".try_acquire_many_owned(1)", "retained output lost its admission reservation"),
                ("undersized response queue", "async_mpsc::channel(event_capacity);",
                 "async_mpsc::channel(2);", "response queue must cover its complete output allowance"),
            ])
            check_mutations(cargo, ROOT / "helios/src/scheduler.rs", CHECKS[5][1], [
                ("physical pending capacity", "lane.tokens.min(self.packed_token_capacity)", "lane.tokens",
                 "pending speculative advance must use physical capacity"),
                ("full lane reservation", "let pages = self.pages_through(request, through);",
                 "let pages = self.pages_through(request, lane.start_position + step.lane_advance_ceiling(lane) as u64);",
                 "queued lane must retain full target and draft page reservation"),
            ])
            check_mutations(cargo, ROOT / "helios/src/scheduler/checkpoints.rs", CHECKS[7][1], [
                ("dropped multi-chunk budgeted-anchor fallback",
                 "accounting.budgeted_anchor = Some((raw_anchor, request.prompt_tokens, chosen));",
                 "accounting.budgeted_anchor = None;",
                 "multi-chunk prefill must retain budgeted-anchor prompt-end fallback"),
            ])
            check_mutations(cargo, ROOT / "helios/src/async_transfer/scheduler.rs", CHECKS[8][1], [
                ("unconfirmed async transfer drain",
                 "if stream_drained && self.inflight_io.is_empty() && self.inflight_dma.is_empty() {",
                 "if true {",
                 "unconfirmed drain must not complete into Stopped"),
                ("exceeded background DMA cap",
                 "if prio.is_background() && bg_used >= self.max_bg_dma {",
                 "if false {",
                 "background DMA depth exceeded cap"),
                ("leaked bounce slot on drain",
                 "if let Some(slot) = op.bounce_slot() {\n                            self.free_bounce_slots.push(slot);\n                        }",
                 "let _ = op.bounce_slot();",
                 "bounce slot conservation violated"),
                ("failed drain allowed memory release",
                 "matches!(self.state, ChannelState::Idle | ChannelState::Stopped)",
                 "matches!(self.state, ChannelState::Idle | ChannelState::Stopped | ChannelState::FailedDrain)",
                 "failed drain must retain pinned memory"),
                ("failed io signaled success cookie",
                 "                    signal_value: completion_error_sentinel(ErrorCode::IoFailure),",
                 "                    signal_value: op.signal_value,",
                 "failed transfer must signal error sentinel, not success value"),
                ("failed dma signaled success cookie",
                 "                completion_error_sentinel(ErrorCode::CudaFailure)\n            },\n            error: if ok {\n                ErrorCode::Ok\n            } else {\n                ErrorCode::CudaFailure\n            },",
                 "                op.signal_value\n            },\n            error: if ok {\n                ErrorCode::Ok\n            } else {\n                ErrorCode::CudaFailure\n            },",
                 "failed transfer must signal error sentinel, not success value"),
                ("faulted dma freed bounce slot early",
                 "        op.faulted = true;\n        op.hardware_signaled = hardware_signaled;",
                 "        op.faulted = true;\n        op.hardware_signaled = hardware_signaled;\n        if let Some(slot) = op.bounce_slot.take() { self.free_bounce_slots.push(slot); }",
                 "faulted DMA must retain inflight and bounce ownership"),
                ("unflushed io completed ok before flush",
                 "        if ok && !self.inflight_io[pos].flushed {\n            return None;\n        }",
                 "        if false && ok && !self.inflight_io[pos].flushed {\n            return None;\n        }",
                 "unflushed IO must not complete with ok=true before kernel submission"),
                ("hardware-signaled faulted dma clobbered completion slot",
                 "        let completion_slot = if hardware_signaled {\n            None\n        } else {\n            op.completion_slot\n        };",
                 "        let completion_slot = op.completion_slot;",
                 "hardware-signaled faulted DMA must not overwrite live/reused completion slot"),
            ])
            restored_bin = build_test_binary(cargo)
            run_observed_checks(restored_bin, directory, args.java, jar, args.jobs)


if __name__ == "__main__":
    main()
