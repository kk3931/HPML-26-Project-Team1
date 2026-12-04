import os
import sys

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
