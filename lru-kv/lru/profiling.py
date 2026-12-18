"""Named regions for torch.profiler, free when profiling is off.

The model marks each part of a layer (qkv, attention, LRU tracking, eviction,
MLP) with region("..."). While ENABLED is False that is a no-op, so measured
runs pay nothing; harness.profile() turns it on for one untimed run.
"""

from __future__ import annotations

import contextlib

import torch

ENABLED = False


def region(name: str):
    if ENABLED:
        return torch.profiler.record_function(name)
    return contextlib.nullcontext()
