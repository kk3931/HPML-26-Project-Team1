"""Batched generation must give each row the same answer as running it alone."""

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lru.cache import LRUConfig                      # noqa: E402
from lru.model import LRULM                          # noqa: E402
from test_lru_cache import FakeTok, tiny_model           # noqa: E402


class PadTok(FakeTok):
    pad_token_id = 0


def prompts(lengths, seed=1):
    g = torch.Generator().manual_seed(seed)
    return [torch.randint(1, 128, (1, n), generator=g) for n in lengths]


def singles(lm, ps, cfg, **kw):
    out = []
    for p in ps:
        text, st, _ = lm.generate(p, cfg, **kw)
        out.append((text, st))
    return out


@pytest.mark.parametrize("policy", ["lru", "recent"])
@pytest.mark.parametrize("budget", [None, 24])
def test_batch_matches_single(policy, budget):
    """Prompts shorter than the budget, decode past it: rows must match exactly."""
    lm = LRULM(tiny_model(), PadTok())
    ps = prompts([7, 13, 10])
    cfg = LRUConfig(budget=budget, keep_first=2, policy=policy)
    kw = dict(max_new_tokens=30, prefill_chunk=8)
    want = singles(lm, ps, cfg, **kw)
    texts, stats, _ = lm.generate_batch(ps, cfg, **kw)
    for r, (t, st) in enumerate(want):
        assert texts[r] == t, f"row {r} differs"
        assert stats[r].new_tokens == st.new_tokens
        assert stats[r].evicted == st.evicted, (r, stats[r].evicted, st.evicted)
        assert stats[r].batch_size == 3
        assert stats[r].prompt_tokens == ps[r].shape[1]


@pytest.mark.parametrize("policy", ["lru", "recent"])
def test_per_row_budgets_match_single(policy):
    """Each row evicted to its own budget, as if it ran alone with that budget."""
    lm = LRULM(tiny_model(), PadTok())
    ps = prompts([9, 12, 7], seed=7)
    budgets = [16, 26, 20]
    kw = dict(max_new_tokens=30, prefill_chunk=8)
    texts, stats, _ = lm.generate_batch(ps, LRUConfig(budget=budgets, keep_first=2,
                                                      policy=policy), **kw)
    for r, p in enumerate(ps):
        t, st, _ = lm.generate(p, LRUConfig(budget=budgets[r], keep_first=2, policy=policy), **kw)
        assert texts[r] == t, f"row {r} (budget {budgets[r]}) differs"
        assert stats[r].evicted == st.evicted


@pytest.mark.parametrize("policy", ["lru", "recent"])
def test_eviction_during_prefill_matches_single(policy):
    """Prompts longer than their budget, of different lengths, evicting during
    chunked prefill: chunk boundaries must fall where they would alone."""
    lm = LRULM(tiny_model(), PadTok())
    ps = prompts([37, 45, 41], seed=11)
    budgets = [12, 15, 13]
    kw = dict(max_new_tokens=10, prefill_chunk=8)
    texts, stats, _ = lm.generate_batch(ps, LRUConfig(budget=budgets, keep_first=2,
                                                      policy=policy), **kw)
    for r, p in enumerate(ps):
        t, st, _ = lm.generate(p, LRUConfig(budget=budgets[r], keep_first=2, policy=policy), **kw)
        assert texts[r] == t, f"row {r} differs"
        assert stats[r].evicted == st.evicted, (r, stats[r].evicted, st.evicted)


def test_rows_stop_at_their_own_stop_token():
    lm = LRULM(tiny_model(), PadTok())
    ps = prompts([6, 9, 12], seed=3)
    cfg = LRUConfig(budget=None)
    # pick each row's 3rd greedy token as a stop id, so rows end at different steps
    free = singles(lm, ps, cfg, max_new_tokens=12, prefill_chunk=8)
    stop = int(free[1][0].split()[2])
    kw = dict(max_new_tokens=12, prefill_chunk=8, stop_ids=[stop])
    want = singles(lm, ps, cfg, **kw)
    texts, stats, _ = lm.generate_batch(ps, cfg, **kw)
    assert [t for t, _ in want] == texts
    assert [s.hit_cap for _, s in want] == [s.hit_cap for s in stats]
    assert stats[1].new_tokens == 2 and not stats[1].hit_cap


def test_pads_are_not_counted_as_evicted():
    """A short row's pad slots are dropped first and never show up in its stats."""
    lm = LRULM(tiny_model(), PadTok())
    ps = prompts([4, 20], seed=5)
    cfg = LRUConfig(budget=12, keep_first=2)
    texts, stats, _ = lm.generate_batch(ps, cfg, max_new_tokens=4, prefill_chunk=32)
    _, alone = lm.generate(ps[0], cfg, max_new_tokens=4, prefill_chunk=32)[:2]
    # short row: 4 prompt + 4 new = 8 real tokens, under the budget of 12
    assert stats[0].evicted == 0 == alone.evicted
    assert stats[1].evicted > 0


def test_choice_mode_batched():
    lm = LRULM(tiny_model(), PadTok())
    ps = prompts([8, 15])
    cfg = LRUConfig(budget=None)
    texts, stats, logits = lm.generate_batch(ps, cfg, choice_token_ids=[1, 2, 3, 4],
                                             prefill_chunk=8)
    for r, p in enumerate(ps):
        t, _, lg = lm.generate(p, cfg, choice_token_ids=[1, 2, 3, 4], prefill_chunk=8)
        assert texts[r] == t
        assert torch.allclose(torch.tensor(logits[r]), torch.tensor(lg), atol=1e-4)
