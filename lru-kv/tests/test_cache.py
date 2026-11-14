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
