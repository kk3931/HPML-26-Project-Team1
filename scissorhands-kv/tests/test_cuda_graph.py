#!/usr/bin/env python3
"""
cuda_graph=True decodes with _decode_static on the cache's static buffers (cache.py make_static), and
on a GPU replays it from a CUDA graph. On the CPU the static step runs eagerly, so these tests check it
against the eager loop: same tokens, same evictions, same stats. The GPU tests check graph replay
against the static step run eagerly, which runs the very same kernels, so they must match exactly.
"""
import contextlib
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import scissorhands.cache as cache_mod  # noqa: E402
from scissorhands.cache import ScissorhandsConfig  # noqa: E402
from scissorhands.model import ScissorhandsLM, _capture_error, _GraphedDecode  # noqa: E402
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


# Prompt 100, prefill chunks of 32, budget 64: prefill leaves 36 tokens, so decode compresses on the step
# that reaches 65 tokens (step 28: 36 + 29), then every 32 steps (B + 1 - m = 33 left after each).
EVICTING_STEPS = (28, 60, 92)


def test_needle_seen_end_survives_in_place_compression(monkeypatch):
    """attended_pos is a view of the buffers compression rewrites in place; it must keep the last pass's.
    The answer ends on a step that compresses, and the needle is a position that step evicts."""
    _, lm = tiny("qwen3-kv2")
    cfg = CONFIGS["scissorhands"]
    new = EVICTING_STEPS[-1] + 1
    caches, new_cache = [], lm.new_cache
    monkeypatch.setattr(lm, "new_cache", lambda c: caches.append(new_cache(c)) or caches[-1])
    run(lm, cfg, graph=False, new=new)
    cache = caches[-1]
    # what layer 0, KV head 0 attended over in the last pass, less what it kept after compressing
    evicted = sorted(set(cache.attended_pos[0][0, 0].tolist()) - set(cache.layers[0].pos[0, 0].tolist()))
    assert evicted  # the last step did compress
    _, _, eager = run(lm, cfg, graph=False, new=new, watch_positions=evicted[:1])
    _, _, static = run(lm, cfg, graph=True, new=new, watch_positions=evicted[:1])
    assert eager.needle_seen_end > 0
    assert static.needle_seen_end == eager.needle_seen_end


def test_attended_pos_after_an_evicting_step_matches_the_eager_pass():
    """Teacher-forced through decode step 28, which compresses: every layer's attended positions (what
    needle_seen_end reads) must be the ones that step attended over, as in the eager pass, not the
    buffer rewritten in place by its compression."""
    _, lm = tiny("qwen3-kv2")
    cfg = ScissorhandsConfig(**CONFIGS["scissorhands"])
    ids = prompt(100 + EVICTING_STEPS[0] + 1, seed=4)
    eager, static = lm.new_cache(cfg), lm.new_cache(cfg)
    for s in range(0, 100, 32):
        lm._forward(ids[:, s:min(s + 32, 100)], s, eager)
        lm._forward(ids[:, s:min(s + 32, 100)], s, static)
    static.make_static()
    for pos in range(100, ids.shape[1]):
        before = static.compressions()
        lm._forward(ids[:, pos:pos + 1], pos, eager)
        lm._decode_static(ids[:, pos:pos + 1], torch.tensor([pos]), static)
        static.after_static_step(pos)
    assert static.compressions() == eager.compressions() > before  # the last step compressed
    for a, b in zip(eager.attended_pos, static.attended_pos):
        assert torch.equal(a, b)


def test_stop_before_a_sliding_window_ends_the_answer_as_in_the_eager_loop():
    """A stop token shortly before the window: the steps run past it must not raise the window error."""
    _, lm = tiny("mistral-kv2")
    lm.sliding_window = 140  # prompt 100: tokens at positions 100..139 fit
    lm.check_every = 64      # no regular read-back before the window: only the window's can find the stop
    ids, _, _ = run(lm, CONFIGS["full"], graph=False, new=39)
    cut = next(i for i in range(20, 39) if ids.index(ids[i]) == i)  # first produced late, inside the window
    want, _, eager = run(lm, CONFIGS["full"], graph=False, new=200, stop_ids=[ids[cut]])
    got, _, static = run(lm, CONFIGS["full"], graph=True, new=200, stop_ids=[ids[cut]])
    assert got == want == ids[:cut]
    for k in STATS:
        assert getattr(static, k) == getattr(eager, k), k
    # no stop token: both feed the token at position 140 and raise there
    for graph in (False, True):
        with pytest.raises(ValueError, match="position 140"):
            run(lm, CONFIGS["full"], graph=graph, new=200)


def test_capture_error_turns_an_out_of_memory_chain_into_out_of_memory():
    def chained(inner):
        try:
            try:
                raise inner
            except Exception:
                raise RuntimeError("operation failed due to a previous error during capture")
        except RuntimeError as e:
            return e

    e = chained(torch.cuda.OutOfMemoryError("CUDA out of memory. Tried to allocate 2.00 MiB"))
    err = _capture_error(e)
    assert isinstance(err, torch.cuda.OutOfMemoryError) and err is not e.__context__
    e = chained(RuntimeError("CUDA error: out of memory"))  # an OOM reported as a plain CUDA error
    assert isinstance(_capture_error(e), torch.cuda.OutOfMemoryError)
    oom = torch.cuda.OutOfMemoryError("CUDA out of memory")
    assert _capture_error(oom) is oom
    other = chained(ValueError("bad shape"))
    assert _capture_error(other) is other


def test_an_out_of_memory_error_while_capturing_comes_out_as_one(monkeypatch):
    """Ending a capture that an OOM broke raises its own error (here from the fake torch.cuda.graph's
    exit); _GraphedDecode must still raise OutOfMemoryError, which the eval scripts record as OOM."""
    class Stream:
        def wait_stream(self, other):
            pass

    @contextlib.contextmanager
    def graph(g, stream=None):
        try:
            yield
        finally:  # capture_end
            raise RuntimeError("operation failed due to a previous error during capture")

    monkeypatch.setattr(torch.cuda, "Stream", Stream)
    monkeypatch.setattr(torch.cuda, "current_stream", Stream)
    monkeypatch.setattr(torch.cuda, "stream", lambda s: contextlib.nullcontext())
    monkeypatch.setattr(torch.cuda, "CUDAGraph", object)
    monkeypatch.setattr(torch.cuda, "graph", graph)
    steps = []

    class LM:
        def _decode_step(self, cache, state):
            steps.append(len(steps))
            if len(steps) == 2:  # the step being captured
                raise torch.cuda.OutOfMemoryError("CUDA out of memory. Tried to allocate 20.00 MiB")

    g = _GraphedDecode(LM(), None, None)
    g()  # the eager warmup step
    with pytest.raises(torch.cuda.OutOfMemoryError, match="Tried to allocate"):
        g()
    assert g.graph is None and g.captures == 0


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
    lm.check_every = 5  # more token read-backs between replays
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


@gpu
@pytest.mark.parametrize("name", ["full", "scissorhands"])
def test_graph_replay_undoes_steps_past_a_stop_token(name):
    """Stops between read-backs and around evictions: the replayed steps past them are undone exactly."""
    lm = tiny_cuda("qwen3-kv2")
    cfg = ScissorhandsConfig(**CONFIGS[name])
    lm._replay = False
    ids, _, _ = lm.generate(prompt(100), cfg, max_new_tokens=120, prefill_chunk=32)
    for cut in (1, 7, 30, 31, 33, 61, 100):
        stop = [ids[cut]]
        lm._replay = False
        want, _, eager = lm.generate(prompt(100), cfg, max_new_tokens=120, prefill_chunk=32, stop_ids=stop,
                                     watch_positions=[3, 50])
        lm._replay = True
        got, _, graphed = lm.generate(prompt(100), cfg, max_new_tokens=120, prefill_chunk=32, stop_ids=stop,
                                      watch_positions=[3, 50])
        assert got == want == ids[:ids.index(ids[cut])], cut
        for k in STATS + ("needle_seen_end",):
            assert getattr(graphed, k) == getattr(eager, k), (cut, k)
