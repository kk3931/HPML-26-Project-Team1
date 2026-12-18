import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from modified.transformers.cache_utils import EvictLayer  # noqa: E402

B, H, D, PROMPT, BUDGET, RESIDUAL, STEPS = 2, 2, 8, 10, 128, 64, 400


def run_layer(host_cache_len, new_kv):
    """Drive one EvictLayer the way the patched attention does: write the new token's K/V at
    cache_seqlens (what flash_attn_with_kvcache does), then post_attention_update(1).
    host_cache_len only decides *when* to evict, which does not depend on the eviction mode,
    so a mode without a query buffer (CUR scoring) is enough."""
    torch.manual_seed(0)  # the CUR projection is random
    layer = EvictLayer(0, BUDGET, RESIDUAL, "cur_fixed_gauss", rkv_lambda=None, smooth=False,
                       verbose=False, host_cache_len=host_cache_len)
    layer.prepare(new_kv[0][:, :PROMPT], None)
    layer.k_cache[:, :PROMPT] = new_kv[0][:, :PROMPT]
    layer.v_cache[:, :PROMPT] = new_kv[1][:, :PROMPT]
    layer.post_attention_update(PROMPT)
    lens, evictions = [], []
    real_evict = layer._run_eviction
    layer._run_eviction = lambda cur_len: (evictions.append(cur_len), real_evict(cur_len))
    for t in range(PROMPT, STEPS):
        pos = int(layer.cache_seqlens[0])
        layer.k_cache[:, pos] = new_kv[0][:, t]
        layer.v_cache[:, pos] = new_kv[1][:, t]
        layer.post_attention_update(1)
        lens.append(int(layer.cache_seqlens[0]))
    return layer, lens, evictions


def test_host_cache_len_matches_gpu_cache_len():
    g = torch.Generator().manual_seed(1)
    new_kv = (torch.randn(B, STEPS, H, D, generator=g), torch.randn(B, STEPS, H, D, generator=g))

    base, base_lens, base_ev = run_layer(False, new_kv)
    opt, opt_lens, opt_ev = run_layer(True, new_kv)

    assert len(base_ev) >= 3 and base_ev == opt_ev      # evicts at the same lengths
    assert base_lens == opt_lens                        # same cache length after every step
    assert opt._cur_len == int(opt.cache_seqlens[0])    # host mirror stays exact
    assert torch.equal(base.k_cache, opt.k_cache) and torch.equal(base.v_cache, opt.v_cache)


# ---------------------------------------------------------------- statistics shared with scissorhands-kv
from modified.transformers.cache_utils import EvictCache  # noqa: E402


def test_tracked_positions_are_the_tokens_still_cached():
    """Every slot's recorded position is the token whose K/V the slot holds (each token's K is
    distinct random noise), after several evictions."""
    g = torch.Generator().manual_seed(2)
    new_kv = (torch.randn(B, STEPS, H, D, generator=g), torch.randn(B, STEPS, H, D, generator=g))
    layer, lens, evictions = run_layer(False, new_kv)
    assert layer.n_evictions == len(evictions) >= 3 and layer.eviction_seconds() > 0
    assert layer.cumulative_length == STEPS
    for row in range(B):
        pos = layer.held_positions(row).long()                    # [len, Hkv]
        assert pos.shape == (lens[-1], H)
        for h in range(H):
            assert len(set(pos[:, h].tolist())) == lens[-1]       # no token held twice
            assert torch.equal(layer.k_cache[row, :lens[-1], h], new_kv[0][row, pos[:, h], h])
        assert pos.max() == STEPS - 1                             # the latest token is cached


def test_row_stats_match_scissorhands_definitions():
    g = torch.Generator().manual_seed(3)
    new_kv = (torch.randn(B, STEPS, H, D, generator=g), torch.randn(B, STEPS, H, D, generator=g))
    layer, lens, _ = run_layer(False, new_kv)
    snap = {"positions": [layer.held_positions(0)] * 2, "total": STEPS, "evictions": layer.n_evictions}
    st = EvictCache.row_stats(snap, needle=[STEPS - 1])
    assert st["needle_seen"] == 1.0 and st["evictions"] == layer.n_evictions
    kept = st["kept_by_position"]
    assert len(kept) == 10 and all(0 <= k <= 1 for k in kept) and kept[-1] == max(kept)
    # shares x tokens per tenth add up to the tokens cached per head
    assert sum(k * STEPS / 10 for k in kept) == pytest.approx(lens[-1], abs=1e-2)
    # a token that was evicted from every head
    evicted = sorted(set(range(STEPS)) - set(layer.held_positions(0).flatten().tolist()))
    assert EvictCache.row_stats(snap, needle=[evicted[0]])["needle_seen"] == 0.0
    # nothing evicted: no kept_by_position; no needle: no needle_seen
    st = EvictCache.row_stats({**snap, "evictions": 0})
    assert st["kept_by_position"] is None and st["needle_seen"] is None


def test_positions_follow_batch_shrinking():
    g = torch.Generator().manual_seed(4)
    new_kv = (torch.randn(B, STEPS, H, D, generator=g), torch.randn(B, STEPS, H, D, generator=g))
    layer, _, _ = run_layer(False, new_kv)
    row1 = layer.held_positions(1)
    layer.batch_select_indices(torch.tensor([1]))
    assert torch.equal(layer.held_positions(0), row1)
