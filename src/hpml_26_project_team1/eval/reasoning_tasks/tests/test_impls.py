import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from impls import CHECK_EVERY, IMPLS, impl_options  # noqa: E402


def test_levels_are_cumulative():
    opts = [impl_options(name) for name in IMPLS]
    assert opts[0] == {"host_cache_len": False, "check_every": 1, "cuda_graph": False}
    assert opts[1] == {"host_cache_len": True, "check_every": CHECK_EVERY, "cuda_graph": False}
    assert opts[2] == {"host_cache_len": True, "check_every": CHECK_EVERY, "cuda_graph": True}


def test_cuda_graph_needs_the_eviction_cache():
    assert impl_options("cudagraph", evict_cache=False) == impl_options("nosync")


def test_unknown_impl_rejected():
    with pytest.raises(ValueError, match="unknown impl"):
        impl_options("fast")
