"""Opt-in NVTX annotations for the native resident runtime."""

from contextlib import contextmanager
import os

import _torch


@contextmanager
def device_range(name, enabled=None):
    if enabled is None:
        enabled = os.environ.get("KUDAPOOL_PROFILE") == "1"
    if not enabled:
        yield
        return
    _torch._nvtx_push(name)
    try:
        yield
    finally:
        _torch._nvtx_pop()
