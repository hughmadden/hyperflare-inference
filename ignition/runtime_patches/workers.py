# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Install compiler fixes in fresh dependency worker processes."""

from collections.abc import Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps
import inspect

from torch._inductor.compile_worker.subproc_pool import SubprocPickler
from torch._inductor.compile_worker.utils import _async_compile_initializer

from . import _replace, apply, apply_triton

_SUBPROCESS_ENV_OVERRIDES: ContextVar[dict[str, str] | None] = ContextVar(
    "flare_subprocess_env_overrides", default=None
)


@contextmanager
def subprocess_env_override(overrides: Mapping[str, str]):
    """Overlay environment variables onto child subprocess launches without mutating `os.environ`."""
    current = _SUBPROCESS_ENV_OVERRIDES.get()
    merged = dict(current) if current else {}
    merged.update({str(key): str(value) for key, value in overrides.items()})
    token = _SUBPROCESS_ENV_OVERRIDES.set(merged)
    try:
        yield
    finally:
        _SUBPROCESS_ENV_OVERRIDES.reset(token)


class CompilerPickler(SubprocPickler):
    def __init__(self):
        apply_triton()

    def loads(self, data):
        apply()
        return super().loads(data)


def initialize_inductor_worker(*args, **kwargs):
    _async_compile_initializer(*args, **kwargs)
    apply()


def _optional_b12x_preparation_hook(name: str):
    try:
        import b12x.preparation as b12x_preparation
    except ModuleNotFoundError as error:
        if error.name in ("b12x", "b12x.preparation"):
            return None
        raise
    return getattr(b12x_preparation, name)


def register_hooks() -> None:
    hook = _optional_b12x_preparation_hook("register_worker_initializer")
    if hook is not None:
        hook(apply_triton)


def unregister_hooks() -> None:
    hook = _optional_b12x_preparation_hook("unregister_worker_initializer")
    if hook is not None:
        hook(apply_triton)


def replacements():
    from torch._inductor import async_compile, autotune_process, cpu_vec_isa, utils as inductor_utils
    from torch._inductor.compile_worker import subproc_pool, utils

    env_source = inspect.getsource(inductor_utils.python_subprocess_env)
    if "os.pathsep.join((torch_package_root, *sys.path))" in env_source:
        env_edits = (
            ("os.pathsep.join((torch_package_root, *sys.path))",
             "os.pathsep.join((*sys.path, torch_package_root))"),
        )
    else:
        env_edits = (
            ('"PYTHONPATH": os.environ.get(\n            "TORCH_CUSTOM_PYTHONPATH", os.pathsep.join(sys.path)\n        ),',
             '"PYTHONPATH": os.environ.get(\n'
             '            "TORCH_CUSTOM_PYTHONPATH",\n'
             '            os.pathsep.join((*sys.path, os.path.dirname(os.path.dirname(os.path.abspath(torch.__file__))))),\n'
             '        ),'),
        )
    base_env = _replace(inductor_utils.python_subprocess_env, env_edits)

    @wraps(inductor_utils.python_subprocess_env)
    def patched_env():
        env = base_env()
        overrides = _SUBPROCESS_ENV_OVERRIDES.get()
        if overrides:
            env = dict(env)
            env.update(overrides)
        return env
    return (
        (subproc_pool, "SubprocPickler", CompilerPickler),
        (inductor_utils, "python_subprocess_env", patched_env),
        (subproc_pool, "python_subprocess_env", patched_env),
        (autotune_process, "python_subprocess_env", patched_env),
        (cpu_vec_isa, "python_subprocess_env", patched_env),
        (utils, "_async_compile_initializer", initialize_inductor_worker),
        (async_compile, "_async_compile_initializer", initialize_inductor_worker),
        (subproc_pool, "_async_compile_initializer", initialize_inductor_worker),
    )
