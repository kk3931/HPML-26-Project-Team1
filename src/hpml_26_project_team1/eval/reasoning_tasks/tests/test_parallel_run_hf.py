import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from parallel_run_hf import scoring_limit  # noqa: E402


@pytest.mark.parametrize("limit, n_examples, expected", [
    (-1, None, -1),   # VaSE default: score everything
    (50, None, 50),   # VaSE: limit is scoring-only, unchanged
    (-1, 10, 10),     # n_examples alone: score what was generated
    (50, 10, 10),     # limit beyond generated questions is capped (was a crash)
    (5, 10, 5),       # limit below n_examples still scores a subset, as in VaSE
])
def test_scoring_limit(limit, n_examples, expected):
    assert scoring_limit(limit, n_examples) == expected
