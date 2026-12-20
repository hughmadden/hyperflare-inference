#!/usr/bin/env python3
"""Check bounded Selene GDSF-Clock TLA+ models, Rust conformance, and mutations."""

from __future__ import annotations

import argparse
import shutil
import subprocess
import tempfile
from pathlib import Path

MODEL = Path(__file__).resolve().parent
ROOT = MODEL.parent.parent


def run(cmd: list[str], *, cwd: Path = ROOT, quiet: bool = False) -> str:
    result = subprocess.run(
        cmd,
        cwd=cwd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        check=False,
    )
    if not quiet and result.stdout:
        print(result.stdout, end="", flush=True)
    if result.returncode != 0:
        raise subprocess.CalledProcessError(result.returncode, cmd, output=result.stdout)
    return result.stdout


def tlc_cmd(java: str, jar: Path, directory: Path, module: str, *, workers: int = 4) -> list[str]:
    tmp_dir = directory / f"tmp-{module}"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    return [
        java,
        "-XX:+UseParallelGC",
        "-Xmx2g",
        f"-Djava.io.tmpdir={tmp_dir}",
        "-cp",
        str(jar),
        "tlc2.TLC",
        "-workers",
        str(workers),
        "-metadir",
        str(directory / f"states-{module}"),
        "-config",
        f"{module}.cfg",
        f"{module}.tla",
    ]


def check_mutations(
    cargo: list[str], source: Path, test: str, mutations: list[tuple[str, str, str, str]]
) -> None:
    original = source.read_text()
    try:
        for name, needle, replacement, expected in mutations:
            if original.count(needle) != 1:
                raise RuntimeError(f"mutation needle count != 1 for {name} in {source}")
            source.write_text(original.replace(needle, replacement, 1))
            try:
                run(cargo + [test, "--", "--exact"], quiet=True)
            except subprocess.CalledProcessError as failure:
                if expected not in (failure.output or ""):
                    raise RuntimeError(
                        f"{name} failed for an unexpected reason:\n{failure.output}"
                    ) from failure
                print(f"Detected Rust mutation: {name}", flush=True)
            else:
                raise RuntimeError(f"Selene GDSF verification missed mutation: {name}")
            finally:
                source.write_text(original)
    finally:
        source.write_text(original)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--java", default="java", help="Java 11 or later executable")
    parser.add_argument("--tlc-jar", required=True, type=Path, help="path to tla2tools.jar")
    parser.add_argument("--target-dir", type=Path, help="isolated Cargo target directory")
    parser.add_argument("--workers", type=int, default=4, help="TLC worker threads")
    parser.add_argument("--offline", action="store_true", help="pass --offline to cargo")
    parser.add_argument("--mutations", action="store_true", help="run Rust mutation checks")
    args = parser.parse_args()

    jar = args.tlc_jar.resolve(strict=True)
    with tempfile.TemporaryDirectory(prefix="selene-gdsf-") as scratch:
        directory = Path(scratch)
        for name in [
            "SeleneGdsf.tla",
            "SeleneGdsf.cfg",
            "SeleneGdsfInferredClockBug.tla",
            "SeleneGdsfInferredClockBug.cfg",
        ]:
            shutil.copyfile(MODEL / name, directory / name)

        print("Running exhaustive TLC check on SeleneGdsf.tla...", flush=True)
        run(tlc_cmd(args.java, jar, directory, "SeleneGdsf", workers=args.workers), cwd=directory)

        print("Running negative TLC bug-injection check on SeleneGdsfInferredClockBug.tla...", flush=True)
        try:
            run(
                tlc_cmd(args.java, jar, directory, "SeleneGdsfInferredClockBug", workers=1),
                cwd=directory,
                quiet=True,
            )
        except subprocess.CalledProcessError as failure:
            if "Action property NoInvalidationClockAdvance is violated" not in (failure.output or ""):
                raise RuntimeError("SeleneGdsfInferredClockBug failed for unexpected reason") from failure
            print("Detected negative TLA+ bug: NoInvalidationClockAdvance", flush=True)
        else:
            raise RuntimeError("SeleneGdsfInferredClockBug unexpectedly passed TLC")

    cargo = ["cargo", "test", "--locked", "--manifest-path", "selene/Cargo.toml", "--lib"]
    if args.offline:
        cargo.append("--offline")
    if args.target_dir:
        cargo.extend(["--target-dir", str(args.target_dir.resolve())])

    for test in [
        "shared::index::tests::gdsf_tla_conformance_all_modeled_transitions",
        "shared::index::tests::gdsf_differential_oracle_matches_cloned_forest_across_randomized_traces",
        "shared::index::tests::gdsf_mixed_or_inconsistent_prices_fall_back_conservatively_to_lru",
    ]:
        out = run(cargo + [test, "--", "--exact"], quiet=True)
        if "1 passed; 0 failed" not in out:
            raise RuntimeError(f"Rust conformance test {test} did not pass")
        print(f"Passed Rust conformance test: {test}", flush=True)

    if args.mutations:
        check_mutations(
            cargo,
            ROOT / "selene/src/shared/index.rs",
            "shared::index::tests::gdsf_tla_conformance_all_modeled_transitions",
            [
                (
                    "monotonic inflation clock advance bypass",
                    "                if selection.reclaimed_units > 0 && prio > 0 {\n"
                    "                    self.inflation_l = self.inflation_l.max(prio);\n"
                    "                }",
                    "                let _ = prio;",
                    "assertion `left == right` failed",
                ),
                (
                    "global reuse multiplier bypass",
                    "pub const GDSF_REUSE_MULTIPLIER: u128 = 4;",
                    "pub const GDSF_REUSE_MULTIPLIER: u128 = 1;",
                    "assertion `left == right` failed",
                ),
                (
                    "exact leaf cascade denominator bypass",
                    "        let density = (mult.saturating_mul(u128::from(marginal_ns))) / u128::from(reclaimed);",
                    "        let density = (mult.saturating_mul(u128::from(marginal_ns))) / u128::from(node.evict_units);",
                    "assertion `left == right` failed",
                ),
            ],
        )
        check_mutations(
            cargo,
            ROOT / "selene/src/shared/index.rs",
            "shared::index::tests::gdsf_mixed_or_inconsistent_prices_fall_back_conservatively_to_lru",
            [
                (
                    "unpriced mixed-policy LRU fallback guard bypass",
                    "        if !self.unpriced_leaves.is_empty()\n"
                    "            && self\n"
                    "                .unpriced_leaves\n"
                    "                .iter()\n"
                    "                .any(|&(_, key)| evictable(&self.nodes[&key]))\n"
                    "        {\n"
                    "            return self.lru_fallback_selection(need_row, &evictable, &keep);\n"
                    "        }",
                    "        let _ = &self.unpriced_leaves;",
                    "assertion `left == right` failed",
                ),
            ],
        )
        check_mutations(
            cargo,
            ROOT / "selene/src/shared/index.rs",
            "shared::index::tests::gdsf_tla_conformance_all_modeled_transitions",
            [
                (
                    "inadmissible heap lower-bound pruning bypass",
                    "        let density = (mult.saturating_mul(u128::from(marginal_ns)))\n"
                    "            / u128::from(node.cascade_units_unkept);",
                    "        let density = (mult.saturating_mul(u128::from(marginal_ns)))\n"
                    "            / u128::from(node.evict_units);",
                    "assertion `left == right` failed",
                ),
            ],
        )
        check_mutations(
            cargo,
            ROOT / "selene/src/memory.rs",
            "memory::tests::memory_gdsf_completion_touch_does_not_award_reuse_multiplier",
            [
                (
                    "completion touch false reuse-multiplier promotion",
                    "    fn touched(&mut self, key: &PrefixKey) {\n"
                    "        self.index.touch(key);\n"
                    "    }",
                    "    fn touched(&mut self, key: &PrefixKey) {\n"
                    "        self.index.record_reuse(key);\n"
                    "    }",
                    "completion touch must not grant GDSF reuse multiplier to 1-shot checkpoints",
                ),
            ],
        )
    print("SeleneGdsf formal verification PASSED!", flush=True)


if __name__ == "__main__":
    main()
