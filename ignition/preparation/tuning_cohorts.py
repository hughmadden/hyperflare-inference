# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Heterogeneous device cohorts for multi-host preparation and autotuning."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class TuningCohort:
    """A rank subgroup sharing identical device identity and memory topology."""

    cohort_id: str
    ranks: tuple[int, ...]
    device_identity: object
    is_integrated: bool

    def __post_init__(self) -> None:
        if not self.cohort_id:
            raise ValueError("cohort_id must be non-empty")
        if not self.ranks or tuple(sorted(set(self.ranks))) != tuple(self.ranks):
            raise ValueError(f"cohort ranks must be non-empty, unique, and sorted: {self.ranks!r}")


def build_tuning_cohorts(
    reports: Sequence[tuple[int, object, bool]],
) -> tuple[TuningCohort, ...]:
    """Partition ``(rank, device_identity, is_integrated)`` reports into homogeneous cohorts."""
    if not reports:
        raise ValueError("at least one rank report is required")
    groups: dict[tuple[object, bool], list[int]] = {}
    identities: dict[tuple[object, bool], object] = {}
    for rank, identity, is_integrated in reports:
        key = (identity, bool(is_integrated))
        groups.setdefault(key, []).append(int(rank))
        identities[key] = identity
    ordered = sorted(
        ((tuple(sorted(ranks)), identities[key], key[1]) for key, ranks in groups.items()),
        key=lambda item: item[0][0],
    )
    return tuple(
        TuningCohort(
            cohort_id=f"cohort-{index}",
            ranks=ranks,
            device_identity=identity,
            is_integrated=integrated,
        )
        for index, (ranks, identity, integrated) in enumerate(ordered)
    )


def cohort_for_rank(cohorts: Iterable[TuningCohort], rank: int) -> TuningCohort:
    """Return the cohort owning ``rank``."""
    target = int(rank)
    for cohort in cohorts:
        if target in cohort.ranks:
            return cohort
    raise ValueError(f"rank {target} is absent from all tuning cohorts")


def partition_cross_cohort_requests(
    requests: Sequence[object],
    cohort_ranks: Sequence[int],
) -> tuple[tuple[object, ...], tuple[object, ...]]:
    """Split requests into cohort-local work and cross-cohort collective work.

    Dependency groups stay whole: any request connected to a collective whose
    rank group exits ``cohort_ranks`` is placed in ``cross_cohort`` so every
    participating cohort executes the collective batch in lockstep.
    """
    reqs = tuple(requests)
    if not reqs:
        return (), ()
    member_set = set(cohort_ranks)
    names = {req.name: idx for idx, req in enumerate(reqs)}
    parent = list(range(len(reqs)))

    def root(idx: int) -> int:
        while parent[idx] != idx:
            parent[idx] = parent[parent[idx]]
            idx = parent[idx]
        return idx

    for idx, req in enumerate(reqs):
        for dep in getattr(req, "dependencies", ()):
            if dep in names:
                parent[root(names[dep])] = root(idx)

    cross_roots: set[int] = set()
    for idx, req in enumerate(reqs):
        collective = getattr(req, "collective", None)
        if collective is not None:
            ranks = set(getattr(collective, "ranks", ()))
            if not ranks or not ranks.issubset(member_set):
                cross_roots.add(root(idx))

    local: list[object] = []
    cross: list[object] = []
    for idx, req in enumerate(reqs):
        if root(idx) in cross_roots:
            cross.append(req)
        else:
            local.append(req)
    return tuple(local), tuple(cross)


__all__ = [
    "TuningCohort",
    "build_tuning_cohorts",
    "cohort_for_rank",
    "partition_cross_cohort_requests",
]
