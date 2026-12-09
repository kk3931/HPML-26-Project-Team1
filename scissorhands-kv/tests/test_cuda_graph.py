#!/usr/bin/env python3
"""
cuda_graph=True decodes with _decode_static on the cache's static buffers (cache.py make_static), and
on a GPU replays it from a CUDA graph. On the CPU the static step runs eagerly, so these tests check it
against the eager loop: same tokens, same evictions, same stats. The GPU tests check graph replay
against the static step run eagerly, which runs the very same kernels, so they must match exactly.
"""
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import scissorhands.cache as cache_mod  # noqa: E402
from scissorhands.cache import ScissorhandsConfig  # noqa: E402
from scissorhands.model import ScissorhandsLM  # noqa: E402
from test_cache import _NoTok  # noqa: E402
from test_correctness import prompt, tiny  # noqa: E402

STATS = ("new_tokens", "peak_kv_tokens_per_head", "final_kv_tokens_per_head", "answer_kv_tokens_per_head",
         "final_kv_mb", "full_kv_mb", "compressions", "peak_cache_mb", "q_hist_mb", "evict_tie_share",
         "kept_by_position")

CONFIGS = {
    "full": dict(budget=None),
    "scissorhands": dict(budget=64, history_window=48),
    "scissorhands-short-history": dict(budget=64, history_window=200),  # ring not yet full at the start
    "normalized": dict(budget=64, history_window=48, normalize_scores=True, keep_first=4),
    "linear": dict(budget=64, history_window=48, layer_schedule="linear"),
    "random": dict(budget=64, policy="random", seed=3),
    "recent": dict(budget=64, policy="recent"),
}


def run(lm, cfg, graph, T=100, new=150, **kw):
    lm.cuda_graph = graph
    return lm.generate(prompt(T), ScissorhandsConfig(**cfg), max_new_tokens=new, prefill_chunk=32, **kw)


@pytest.mark.parametrize("name", sorted(CONFIGS))
@pytest.mark.parametrize("setup", ["qwen3-kv2", "llama-mha"])
def test_static_decode_matches_eager_loop(setup, name):
    _, lm = tiny(setup)
    ids, _, eager = run(lm, CONFIGS[name], graph=False)
    ids_s, _, static = run(lm, CONFIGS[name], graph=True)
    assert ids_s == ids
    for k in STATS:
        assert getattr(static, k) == getattr(eager, k), k
    if CONFIGS[name]["budget"] is not None:
        assert static.compressions > 0  # the run must actually evict during decode


def test_full_cache_grows_its_static_buffers(monkeypatch):
    monkeypatch.setattr(cache_mod, "STATIC_GROW", 8)  # grows many times in 150 tokens
    _, lm = tiny("qwen3-kv2")
    ids, _, eager = run(lm, CONFIGS["full"], graph=False)
    ids_s, _, static = run(lm, CONFIGS["full"], graph=True)
    assert ids_s == ids and static.final_kv_tokens_per_head == eager.final_kv_tokens_per_head == 250


def test_needle_seen_end_survives_in_place_compression():
    """attended_pos is a view of the buffers compression rewrites in place; it must keep the last pass's."""
    _, lm = tiny("qwen3-kv2")
    cfg = CONFIGS["scissorhands"]
    watch = [3, 50]
    # end on a step that compresses: B + 1 - m = 33 tokens after each, so one every 32 steps
    _, _, eager = run(lm, cfg, graph=False, new=1 + 32 * 3, watch_positions=watch)
    _, _, static = run(lm, cfg, graph=True, new=1 + 32 * 3, watch_positions=watch)
    assert static.needle_seen_end == eager.needle_seen_end


def test_cpu_has_no_graph_and_stop_ids_still_end_early():
    _, lm = tiny("qwen3-kv2")
    ids, _, _ = run(lm, CONFIGS["scissorhands"], graph=False, new=30)
    ids_s, _, st = run(lm, CONFIGS["scissorhands"], graph=True, new=30, stop_ids=[ids[10]])
    assert ids_s == ids[:ids.index(ids[10])] and st.graph_captures is None


@pytest.mark.parametrize("check_every", [1, 5, 16])
@pytest.mark.parametrize("name", ["scissorhands", "full", "random"])
def test_stop_token_anywhere_gives_the_eager_answer_and_stats(name, check_every):
    """Stops land between checks, right before and after evictions (every 32 steps here), and on the
    first token: the steps run past them must be undone exactly, stats included."""
    _, lm = tiny("qwen3-kv2")
    lm.check_every = check_every
    ids, _, _ = run(lm, CONFIGS[name], graph=False, new=120)
    for cut in (0, 1, 7, 30, 31, 32, 33, 47, 63, 64, 65, 100):
        stop = [ids[cut]]
        want, _, eager = run(lm, CONFIGS[name], graph=False, new=120, stop_ids=stop, watch_positions=[3, 50])
        got, _, static = run(lm, CONFIGS[name], graph=True, new=120, stop_ids=stop, watch_positions=[3, 50])
        assert got == want, cut
        for k in STATS + ("needle_seen_end",):
            assert getattr(static, k) == getattr(eager, k), (cut, k)


# ---------------------------------------------------------------- GPU: graph replay vs the static step
gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graphs need a GPU")


def tiny_cuda(setup):
    model, _ = tiny(setup)
    return ScissorhandsLM(model.cuda(), _NoTok(), cuda_graph=True)


@gpu
@pytest.mark.parametrize("name", ["full", "scissorhands", "linear", "random"])
def test_graph_replay_matches_the_static_step(name, monkeypatch):
    monkeypatch.setattr(cache_mod, "STATIC_GROW", 16)  # full cache: buffers move, graph recaptured
    lm = tiny_cuda("qwen3-kv2")
    lm.check_every = 5  # steps past the stop are undone on the GPU too
    cfg = ScissorhandsConfig(**CONFIGS[name])
    lm._replay = False
    ids, _, eager = lm.generate(prompt(100), cfg, max_new_tokens=150, prefill_chunk=32)
    lm._replay = True
    ids_g, _, graphed = lm.generate(prompt(100), cfg, max_new_tokens=150, prefill_chunk=32)
    assert ids_g == ids
    for k in STATS:
        assert getattr(graphed, k) == getattr(eager, k), k
    # one capture, plus, for the full cache, one per growth: 100 prompt tokens get 116 slots, then 17
    # more each time they fill, at n = 116, 133, ..., 235 while decoding up to n = 249: 8 growths
    assert graphed.graph_captures == (1 if CONFIGS[name]["budget"] is not None else 1 + 8)
