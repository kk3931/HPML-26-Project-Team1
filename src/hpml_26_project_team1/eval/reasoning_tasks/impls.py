"""Named decode-loop optimizations ("impls"), applied cumulatively on top of VaSE's code.

`--impl NAME` selects one level; results land under .../n_{Q}/{NAME}/... so every level's
results, profiles, and figures sit side by side. Each level keeps the outputs of the previous
one up to numerical / sampling noise (checked with profiling/check_equivalence.py).

    baseline  VaSE's generation loop and eviction cache as imported (no changes)
    nosync    removes per-step GPU->CPU synchronizations:
              - EvictLayer tracks the cache length as a Python int instead of reading
                cache_seqlens back from the GPU in every layer at every step
              - batch_exist_generate checks for finished rollouts every CHECK_EVERY steps
                instead of every step; rollouts that finished in between are fed EOS
                tokens until the check removes them
    cudagraph nosync, plus the decode forward replayed from a captured CUDA graph (cuda_graph.py)
              instead of launching its kernels one by one from Python; eviction steps and
              prefill run eagerly, and the graph is recaptured when the batch shrinks;
              methods without the eviction cache (dense) run as nosync
"""

IMPLS = ("baseline", "nosync", "cudagraph")
CHECK_EVERY = 16  # decode steps between finished-rollout checks under nosync


def impl_options(name, evict_cache=True):
    """Feature switches for one impl level (later levels include earlier ones).
    evict_cache: the run uses EvictCache; CUDA graphs are only built for it."""
    if name not in IMPLS:
        raise ValueError(f"unknown impl {name!r}; choose from {IMPLS}")
    level = IMPLS.index(name)
    return {
        "host_cache_len": level >= IMPLS.index("nosync"),
        "check_every": CHECK_EVERY if level >= IMPLS.index("nosync") else 1,
        "cuda_graph": evict_cache and level >= IMPLS.index("cudagraph"),
    }
