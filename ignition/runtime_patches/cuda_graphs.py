# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Backport CUDAGraph destroy callbacks and object retention when Torch omits them."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable
import weakref


class _RetainedCallbacks:
    """Hold destroy callbacks and retained objects for one CUDAGraph capture cycle.

    A CUDAGraph owns one holder and arms a weakref.finalize bound to ``fire``.
    The holder does not reference the graph so garbage collection still fires
    the finalizer; replay streams are mirrored onto the holder when a caller
    requests synchronization before release.
    """

    def __init__(self) -> None:
        self.callbacks: OrderedDict[int, Callable[[], None]] = OrderedDict()
        self.objects: OrderedDict[int, object] = OrderedDict()
        self.replay_streams: set[object] = set()
        self.sync_before_fire: bool = False
        self._fired: bool = False

    def fire(self) -> None:
        if self._fired:
            return
        self._fired = True
        if self.sync_before_fire:
            for stream in self.replay_streams:
                try:
                    stream.synchronize()
                except Exception:
                    pass
        for callback in list(self.callbacks.values()):
            try:
                callback()
            except Exception:
                pass
        self.callbacks.clear()
        self.objects.clear()


def _arm_retained(self) -> None:
    self._retained = _RetainedCallbacks()
    self._retained_finalizer = weakref.finalize(self, self._retained.fire)


def register_destroy_callback(
    self,
    cb: Callable[[], None],
    *,
    synchronize_before_release: bool = False,
):
    from torch.utils.hooks import RemovableHandle

    if not hasattr(self, "_retained"):
        _arm_retained(self)
    if synchronize_before_release:
        self._retained.sync_before_fire = True
    handle = RemovableHandle(self._retained.callbacks)
    self._retained.callbacks[handle.id] = cb
    return handle


def retain_object(
    self,
    obj: object,
    *,
    synchronize_before_release: bool = False,
):
    from torch.utils.hooks import RemovableHandle

    if not hasattr(self, "_retained"):
        _arm_retained(self)
    if synchronize_before_release:
        self._retained.sync_before_fire = True
    handle = RemovableHandle(self._retained.objects)
    self._retained.objects[handle.id] = obj
    return handle


def replacements():
    import torch
    from torch.cuda import graphs

    cls = graphs.CUDAGraph
    if hasattr(cls, "register_destroy_callback") and hasattr(cls, "retain_object"):
        return ()

    original_new = cls.__new__
    original_replay = cls.replay
    original_reset = cls.reset

    def patched_new(graph_cls, keep_graph: bool = False):
        instance = original_new(graph_cls, keep_graph)
        instance._retained_finalizer = None
        instance._arm_retained()
        return instance

    def patched_replay(self) -> None:
        if getattr(self, "_retained", None) is not None and self._retained.sync_before_fire:
            self._retained.replay_streams.add(torch.cuda.current_stream())
        original_replay(self)

    def patched_reset(self) -> None:
        retained = getattr(self, "_retained", None)
        if retained is not None:
            retained.fire()
        finalizer = getattr(self, "_retained_finalizer", None)
        if finalizer is not None:
            finalizer.detach()
        self._arm_retained()
        original_reset(self)

    return (
        (graphs, "_RetainedCallbacks", _RetainedCallbacks),
        (cls, "_arm_retained", _arm_retained),
        (cls, "register_destroy_callback", register_destroy_callback),
        (cls, "retain_object", retain_object),
        (cls, "__new__", patched_new),
        (cls, "replay", patched_replay),
        (cls, "reset", patched_reset),
    )


def ensure_installed() -> None:
    """Install the CUDAGraph retention hooks once when Torch omits them."""
    from . import _LOCK

    with _LOCK:
        for owner, name, replacement in replacements():
            setattr(owner, name, replacement)
