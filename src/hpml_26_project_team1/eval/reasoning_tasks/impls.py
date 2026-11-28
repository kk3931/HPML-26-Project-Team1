"""Named decode-loop optimizations ("impls"), applied cumulatively on top of VaSE's code.

`--impl NAME` selects one level; results land under .../n_{Q}/{NAME}/... so every level's
results, profiles, and figures sit side by side. Each level keeps the outputs of the previous
one up to numerical / sampling noise (checked with profiling/check_equivalence.py).

    baseline  VaSE's generation loop and eviction cache as imported (no changes)
"""

IMPLS = ("baseline",)


def impl_options(name):
    """Feature switches for one impl level (later levels include earlier ones)."""
    if name not in IMPLS:
        raise ValueError(f"unknown impl {name!r}; choose from {IMPLS}")
    return {}
