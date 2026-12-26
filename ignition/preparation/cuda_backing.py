# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Preparation storage checks shared by allocation, capture and native handoff."""

from contextlib import contextmanager


def check_cuda_backing(storage=None):
    """Reject a failed drain or a void native free before reusing storage."""
    from b12x.preparation.types import check_cuda_work

    check_cuda_work()
    if storage is not None:
        error = getattr(storage, "error", None)
        if error is not None:
            raise RuntimeError("native core allocator failed") from error


@contextmanager
def guard_cuda_backing(*owners, storage=None):
    """Pin owners if a CUDA drain or submission with no safe recovery fails.

    A later successful wait does not repair a failed fence. Check both sides
    because nested work can quarantine the process or fail a native free.
    """
    from b12x.preparation.types import quarantine_cuda_work

    try:
        check_cuda_backing(storage)
        yield
        check_cuda_backing(storage)
    except BaseException as error:
        quarantine_cuda_work(*owners, storage)
        error.add_note("CUDA work unconfirmed; backing retained until process exit")
        raise
