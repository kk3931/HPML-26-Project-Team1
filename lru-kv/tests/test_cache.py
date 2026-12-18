"""CPU tests on tiny random models. No GPU, no downloads."""

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lru.cache import LRUCache, LRUConfig          # noqa: E402
from lru.model import LRULM                        # noqa: E402

CONFIGS = ["qwen2", "llama", "qwen3"]


def tiny_model(kind="qwen2", layers=2, heads=4, kv_heads=2, hidden=64, vocab=128):
    """Small randomly initialised model of each supported architecture."""
    from transformers import AutoConfig, AutoModelForCausalLM
    cfg = AutoConfig.for_model(
        kind,
        vocab_size=vocab, hidden_size=hidden, intermediate_size=hidden * 2,
        num_hidden_layers=layers, num_attention_heads=heads,
        num_key_value_heads=kv_heads, max_position_embeddings=512,
        head_dim=hidden // heads, tie_word_embeddings=False,
    )
    torch.manual_seed(0)
    model = AutoModelForCausalLM.from_config(cfg).eval()
    return model


class FakeTok:
    def decode(self, ids, skip_special_tokens=False):
        return " ".join(str(i) for i in ids)


# ---------------------------------------------------------------- correctness

@pytest.mark.parametrize("kind", CONFIGS)
def test_matches_hf_without_eviction(kind):
    """Our forward pass must equal HuggingFace's when nothing is evicted."""
    model = tiny_model(kind)
    ids = torch.randint(0, 128, (1, 40))

    want = model(ids).logits[0, -1].float()
    lm = LRULM(model, FakeTok())
    cache = lm.new_cache(LRUConfig(budget=None))
    got = lm._forward(ids, 0, cache)[0]

    assert torch.allclose(want, got, atol=2e-3), (want - got).abs().max()


def test_fp16_attention_close_to_fp32():
    """Half-precision attention matmuls must give nearly the same logits as fp32."""
    model = tiny_model().half()
    ids = torch.randint(0, 128, (1, 40))
    got = {}
    for fp32 in (False, True):
        lm = LRULM(model, FakeTok(), attn_fp32=fp32)
        got[fp32] = lm._forward(ids, 0, lm.new_cache(LRUConfig(budget=None)))[0].float()
    diff = (got[False] - got[True]).abs().max()
    scale = got[True].abs().max()
    assert diff <= 2e-2 * scale + 1e-3, (diff, scale)


@pytest.mark.parametrize("chunk", [4, 7, 40])
def test_chunked_prefill_matches_single_pass(chunk):
    """Splitting the prompt must not change the answer."""
    model = tiny_model()
    ids = torch.randint(0, 128, (1, 40))
    lm = LRULM(model, FakeTok())

    cache = lm.new_cache(LRUConfig(budget=None))
    want = lm._forward(ids, 0, cache)[0]

    cache = lm.new_cache(LRUConfig(budget=None))
    for s in range(0, 40, chunk):
        got = lm._forward(ids[:, s:s + chunk], s, cache)[0]

    assert torch.allclose(want, got, atol=2e-3), (want - got).abs().max()


# ---------------------------------------------------------------- eviction

def test_budget_is_respected():
    model = tiny_model()
    lm = LRULM(model, FakeTok())
    cache = lm.new_cache(LRUConfig(budget=16))
    ids = torch.randint(0, 128, (1, 8))
    for s in range(0, 80, 8):
        lm._forward(ids, s, cache)
    assert max(cache.kv_tokens()) <= 16
    assert cache.evicted() > 0


def test_evict_slack_batches_evictions():
    """With slack the cache grows past the budget, then is cut back to it in one go."""
    model = tiny_model()
    lm = LRULM(model, FakeTok())
    calls = {}
    sizes = {}
    for slack in (0, 16):
        cache = lm.new_cache(LRUConfig(budget=16, evict_slack=slack))
        n = [0]
        orig = cache._evict
        cache._evict = lambda st, keep, cur, orig=orig: (n.__setitem__(0, n[0] + 1), orig(st, keep, cur))
        ids = torch.randint(0, 128, (1, 8))
        seen = []
        for s in range(0, 96, 8):
            lm._forward(ids, s, cache)
            seen.append(max(cache.kv_tokens()))
        calls[slack], sizes[slack] = n[0], seen
        assert max(seen) <= 16 + slack
        assert cache.evicted() > 0
    assert max(sizes[0]) == 16
    assert 16 in sizes[16] and max(sizes[16]) == 32      # grows to budget + slack, cut back to budget
    assert calls[16] < calls[0] / 2


def test_evict_slack_recent_matches_after_a_cut():
    """Right after a cut, recent with slack keeps exactly what recent without slack keeps."""
    model = tiny_model()
    lm = LRULM(model, FakeTok())
    ids = torch.randint(0, 128, (1, 8))
    caches = {sl: lm.new_cache(LRUConfig(budget=16, policy="recent", evict_slack=sl)) for sl in (0, 16)}
    for s in range(0, 40, 8):          # 40 tokens: slack cache goes 8,16,24,32, then 40 -> cut to 16
        for c in caches.values():
            lm._forward(ids, s, c)
    assert caches[16].kv_tokens()[0] == 16
    for i in range(len(caches[0].layers)):
        assert torch.equal(caches[0].positions(i), caches[16].positions(i))


def _filled_cache(n=10, budget=3, **kw):
    """One layer, one KV head, slots at positions 0..n-1, all last used long ago."""
    cache = LRUCache(1, 1, 1, 4, LRUConfig(budget=budget, **kw))
    cache.append(0, torch.zeros(1, 1, n, 4), torch.zeros(1, 1, n, 4), torch.arange(n))
    cache.layers[0].last_used = torch.zeros(1, 1, n)
    return cache


def test_span_pooling_keeps_the_neighbours_of_a_used_token():
    for pool, want in ((0, {5, 8, 9}), (3, {4, 5, 6})):
        cache = _filled_cache(pool=pool)
        cache.layers[0].last_used[0, 0, 5] = 100.0       # one token used recently
        cache.maybe_evict(0, current_pos=100)
        assert set(cache.positions(0)[0, 0].tolist()) == want, pool


def test_protect_keeps_what_the_question_attends_to():
    cache = _filled_cache(n=10, budget=4, question_share=0.5)
    mass = torch.zeros(1, 1, 10)
    mass[0, 0, 2], mass[0, 0, 3] = 5.0, 4.0              # the question looks at slots 2 and 3
    cache.protect(0, mass, torch.tensor([10]))
    cache.maybe_evict(0, current_pos=10)
    kept = set(cache.positions(0)[0, 0].tolist())
    assert {2, 3} <= kept and len(kept) == 4             # the other two are the newest: 8, 9
    assert kept == {2, 3, 8, 9}


def test_question_scoring_runs_in_generate_and_respects_budget():
    model = tiny_model()
    lm = LRULM(model, FakeTok())
    ids = torch.randint(0, 128, (1, 48))
    base = lm.generate(ids, LRUConfig(budget=16), max_new_tokens=4, prefill_chunk=8)[1]
    cfg = LRUConfig(budget=16, pool=3, question_share=0.5, question_len=6)
    text, stats, _ = lm.generate(ids, cfg, max_new_tokens=4, prefill_chunk=8)
    assert stats.new_tokens == 4 and stats.evicted > 0
    assert stats.peak_kv_tokens <= 16 + 8
    assert lm._qq is None                                 # prefill only
    assert stats.evicted == base.evicted                  # same budget, same number dropped
    # batched, one question length per row
    cfg = LRUConfig(budget=[16, 12], question_share=0.5, question_len=[6, 4])
    texts, all_stats, _ = lm.generate_batch([ids, ids[:, :40]], cfg, max_new_tokens=4, prefill_chunk=8)
    assert all(s.new_tokens == 4 for s in all_stats)


def test_question_queries_match_their_positions():
    """The recorded question queries are the layer queries of those tokens at their prompt positions."""
    model = tiny_model()
    lm = LRULM(model, FakeTok())
    ids = torch.randint(0, 128, (1, 20))
    lm._record_question([ids.view(-1)], [20], LRUConfig(budget=8, question_share=0.5, question_len=5))
    assert len(lm._qq) == lm.num_layers
    assert lm._qq[0].shape[2] == 5
    assert lm._qq_pos[0].tolist() == [15, 16, 17, 18, 19]


def test_no_eviction_under_budget():
    model = tiny_model()
    lm = LRULM(model, FakeTok())
    cache = lm.new_cache(LRUConfig(budget=1000))
    lm._forward(torch.randint(0, 128, (1, 40)), 0, cache)
    assert cache.evicted() == 0
    assert cache.mean_staleness() is None


def test_recent_policy_keeps_the_newest():
    """policy=recent is the reference: after eviction only the last B remain."""
    model = tiny_model()
    lm = LRULM(model, FakeTok())
    cache = lm.new_cache(LRUConfig(budget=16, policy="recent"))
    for s in range(0, 48, 8):
        lm._forward(torch.randint(0, 128, (1, 8)), s, cache)
    pos = cache.layers[0].pos
    assert int(pos.min()) == 48 - 16


def test_keep_first_protects_sinks():
    model = tiny_model()
    lm = LRULM(model, FakeTok())
    cache = lm.new_cache(LRUConfig(budget=16, keep_first=4))
    for s in range(0, 64, 8):
        lm._forward(torch.randint(0, 128, (1, 8)), s, cache)
    pos = cache.layers[0].pos
    for first in range(4):
        assert bool((pos == first).any()), f"token {first} was evicted"


def test_lru_keeps_a_token_that_is_used():
    """A token attended to every step must survive while unused ones go."""
    torch.manual_seed(0)
    cache = LRUCache(num_layers=1, num_heads=2, num_kv_heads=1, head_dim=4,
                     cfg=LRUConfig(budget=4))
    k = torch.randn(1, 1, 8, 4)
    v = torch.randn(1, 1, 8, 4)
    cache.append(0, k, v, torch.arange(8))

    # token 0 used recently, everything else stale
    used = torch.full((1, 1, 8), -1.0)
    used[0, 0, 0] = 7.0
    cache.touch(0, used)
    cache.maybe_evict(0, current_pos=7)

    kept = cache.layers[0].pos.flatten().tolist()
    assert 0 in kept, f"recently used token was evicted: {kept}"
    assert len(kept) == 4


def test_metrics_are_recorded():
    model = tiny_model()
    lm = LRULM(model, FakeTok())
    cache = lm.new_cache(LRUConfig(budget=16))
    for s in range(0, 64, 8):
        lm._forward(torch.randint(0, 128, (1, 8)), s, cache)
    assert cache.mean_staleness() >= 0
    assert 0.0 <= cache.never_used_share() <= 1.0
    shares = cache.kept_by_position(total=64)
    assert len(shares) == 10 and all(0.0 <= s <= 1.0 for s in shares)


def test_bad_config_is_rejected():
    with pytest.raises(ValueError):
        LRUConfig(policy="nonsense")
    with pytest.raises(ValueError):
        LRUConfig(budget=4, keep_first=8)
    with pytest.raises(ValueError):
        LRUConfig(budget=16, evict_slack=-1)
    with pytest.raises(ValueError):
        LRUConfig(budget=16, pool=4)
    with pytest.raises(ValueError):
        LRUConfig(budget=16, question_share=1.5)


# ---------------------------------------------------------------- generation

def test_generate_runs_and_respects_budget():
    model = tiny_model()
    lm = LRULM(model, FakeTok())
    ids = torch.randint(0, 128, (1, 32))
    text, stats, _ = lm.generate(ids, LRUConfig(budget=16),
                                 max_new_tokens=8, prefill_chunk=8)
    assert stats.new_tokens == 8
    assert stats.evicted > 0
    assert stats.peak_kv_tokens <= 16 + 8


def test_choice_mode_returns_logits():
    model = tiny_model()
    lm = LRULM(model, FakeTok())
    ids = torch.randint(0, 128, (1, 24))
    text, stats, logits = lm.generate(ids, LRUConfig(budget=None),
                                      choice_token_ids=[1, 2, 3, 4],
                                      prefill_chunk=8)
    assert len(logits) == 4
    assert stats.new_tokens == 0


def test_energy_meter_is_a_noop_without_gpu():
    from lru.energy import EnergyMeter
    m = EnergyMeter(enabled=True, idle_seconds=0)
    if not torch.cuda.is_available():
        assert not m.enabled
        assert m.stop("prefill") is None


# ------------------------------------------------------------ fair baselines
# The full cache and the reference policies never read last_used, so they must
# not spend time or energy on it: it would flatter LRU in every comparison.

@pytest.mark.parametrize("cfg,tracks", [
    (LRUConfig(budget=None), False),
    (LRUConfig(budget=16, policy="recent"), False),
    (LRUConfig(budget=16, policy="random"), False),
    (LRUConfig(budget=16), True),
])
def test_only_budgeted_lru_tracks_use(monkeypatch, cfg, tracks):
    lm = LRULM(tiny_model(), FakeTok())
    calls = []
    touch = LRUCache.touch
    monkeypatch.setattr(LRUCache, "touch",
                        lambda self, i, u: (calls.append(i), touch(self, i, u)) and None)
    ids = torch.randint(0, 128, (1, 40))
    got = lm.generate(ids, cfg, max_new_tokens=10, prefill_chunk=8)
    assert bool(calls) == tracks

    # forcing the old always-on tracking picks the same tokens
    new_cache = lm.new_cache

    def tracked(c):
        cache = new_cache(c)
        cache.tracks_use = True
        return cache
    monkeypatch.setattr(lm, "new_cache", tracked)
    assert lm.generate(ids, cfg, max_new_tokens=10, prefill_chunk=8)[0] == got[0]


# ------------------------------------------------------------- graphed decode
# Off the GPU, cuda_graph=True runs the fixed-size decode path without capturing
# a graph: the same kernels a graph would replay, so this checks the layout.

@pytest.mark.parametrize("cfg", [
    LRUConfig(budget=16, keep_first=2),
    LRUConfig(budget=16, keep_first=2, pool=3),
    LRUConfig(budget=12, policy="recent"),
    LRUConfig(budget=64),                       # prompt shorter than the budget: pads fill in
    LRUConfig(budget=None),                     # full cache
])
def test_static_decode_matches_eager(cfg):
    model = tiny_model()
    ids = torch.randint(0, 128, (1, 40))
    want = LRULM(model, FakeTok()).generate(ids, cfg, max_new_tokens=30, prefill_chunk=8)
    got = LRULM(model, FakeTok(), cuda_graph=True).generate(ids, cfg, max_new_tokens=30,
                                                            prefill_chunk=8)
    assert got[0] == want[0]                    # same tokens
    assert got[1].new_tokens == want[1].new_tokens == 30
    assert got[1].evicted == want[1].evicted
    if want[1].evicted:
        if cfg.policy == "lru":                # reference policies keep no use statistics
            assert got[1].mean_staleness == pytest.approx(want[1].mean_staleness)
            assert got[1].never_used_share == pytest.approx(want[1].never_used_share)
        assert got[1].kept_by_position == want[1].kept_by_position


def test_static_decode_keeps_the_same_tokens_as_eager():
    """After every step the fixed-size cache holds exactly the eager cache's tokens."""
    model = tiny_model()
    ids = torch.randint(0, 128, (1, 40))
    cfg = LRUConfig(budget=16, keep_first=2, pool=3)
    eager, static = LRULM(model, FakeTok()), LRULM(model, FakeTok())
    ce, cs = eager.new_cache(cfg), static.new_cache(cfg)
    le = eager._forward(ids, 0, ce)
    static._forward(ids, 0, cs)
    cs.make_static(extra=20)
    nxt = le.argmax(-1)
    for p in range(40, 60):
        pos = torch.tensor([[p]])
        le = eager._forward(nxt.view(1, 1), 0, ce, positions=pos)
        ls = static._forward(nxt.view(1, 1), 0, cs, positions=pos)
        assert torch.allclose(le, ls, atol=1e-5)
        for a, b in zip(ce.layers, cs.layers):
            real = b.pos[..., :-1] >= 0          # last slot is the free one
            assert torch.equal(b.pos[..., :-1][real].view(a.pos.shape), a.pos)
        nxt = le.argmax(-1)


def test_static_decode_falls_back_when_unsupported():
    model = tiny_model()
    lm = LRULM(model, FakeTok(), cuda_graph=True)
    assert not lm._static_decode_ok(2, LRUConfig(budget=16))               # batch of 2
    assert not lm._static_decode_ok(1, LRUConfig(budget=16, policy="random"))
    assert not lm._static_decode_ok(1, LRUConfig(budget=16, evict_slack=8))
    assert lm._static_decode_ok(1, LRUConfig(budget=16))
    ids = torch.randint(0, 128, (1, 40))
    texts, stats, _ = lm.generate_batch([ids, ids[:, :30]], LRUConfig(budget=16), max_new_tokens=5)
    assert [s.new_tokens for s in stats] == [5, 5]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_cuda_graph_matches_eager_on_gpu():
    model = tiny_model().cuda()
    ids = torch.randint(0, 128, (1, 40))
    for cfg in (LRUConfig(budget=16, keep_first=2, pool=3), LRUConfig(budget=None)):
        want = LRULM(model, FakeTok()).generate(ids, cfg, max_new_tokens=30, prefill_chunk=8)
        lm = LRULM(model, FakeTok(), cuda_graph=True)
        got = lm.generate(ids, cfg, max_new_tokens=30, prefill_chunk=8)
        again = lm.generate(ids, cfg, max_new_tokens=30, prefill_chunk=8)   # reuses the graph
        assert got[0] == want[0] == again[0]
        assert got[1].evicted == want[1].evicted == again[1].evicted


def test_newest_use_matches_the_per_head_rule():
    """The cheaper tracking marks exactly the tokens the per-head definition marks."""
    from lru.model import _newest_use
    torch.manual_seed(0)
    b, hkv, g, L, n = 2, 2, 8, 16, 64
    key_pos = torch.arange(n).view(1, 1, 1, 1, n).expand(b, hkv, 1, 1, n).clone()
    key_pos[1, :, :, :, :5] = -1                              # pads in one row
    q_pos = torch.arange(n - L, n).view(1, 1, 1, L, 1).expand(b, 1, 1, L, 1).clone()
    q_pos[1, :, :, -2:] = -1                                  # pad queries too
    valid = (key_pos <= q_pos) & (key_pos >= 0)
    for scale in (0.0, 1.0, 4.0):                             # 0 = exact ties with the threshold
        logits = scale * torch.randn(b, hkv, g, L, n)
        logits = logits.masked_fill(~valid & valid.any(-1, keepdim=True), float("-inf"))
        probs = torch.softmax(logits, dim=-1)
        used = (probs >= 1.0 / valid.sum(-1, keepdim=True).clamp(min=1)) & valid
        want = torch.where(used, q_pos.float(), torch.full_like(probs, -1.0)).amax(dim=(2, 3))
        assert torch.equal(_newest_use(probs, valid, q_pos), want)
