import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from modified.transformers.cache_utils import EvictLayer  # noqa: E402

B, HQ, D, RESIDUAL, BUDGET = 2, 4, 8, 8, 16


def attn_layer(device_q_pos):
    return EvictLayer(0, BUDGET, RESIDUAL, "range_sink_sample_attn", rkv_lambda=None, smooth=True,
                      verbose=False, host_cache_len=True, device_q_pos=device_q_pos)


@pytest.mark.parametrize("prompt_len", [3, RESIDUAL, 2 * RESIDUAL + 3])
def test_device_q_pos_fills_query_buffer_like_host_pos(prompt_len):
    g = torch.Generator().manual_seed(0)
    prompt = torch.randn(B, HQ, prompt_len, D, generator=g)
    steps = [torch.randn(B, HQ, 1, D, generator=g) for _ in range(3 * RESIDUAL + 1)]  # wraps around
    host, dev = attn_layer(False), attn_layer(True)
    for layer in (host, dev):
        layer.update_queries(prompt)
    for q in steps:
        for layer in (host, dev):
            layer.update_queries(q)
        assert torch.equal(host.queries, dev.queries)
        assert int(dev._q_pos) == host._q_write_pos


def test_evicts_at_predicts_the_steps_that_evict():
    """GraphedDecode runs a step eagerly when evicts_at(_cur_len + 1): that must be exactly the
    decode steps on which post_attention_update evicts."""
    layer = EvictLayer(0, BUDGET, RESIDUAL, "cur_fixed_gauss", rkv_lambda=None, smooth=False,
                       verbose=False, host_cache_len=True)
    layer.prepare(torch.zeros(B, 5, 2, D), None)
    layer.post_attention_update(5)
    evicted = []
    layer._run_eviction = lambda cur_len: (evicted.append(cur_len), setattr(layer, "_cur_len", BUDGET))
    predicted, actual = [], []
    for step in range(100):
        predicted.append(layer.evicts_at(layer._cur_len + 1))
        n = len(evicted)
        layer.post_attention_update(1)
        actual.append(len(evicted) > n)
    assert sum(actual) >= 5 and predicted == actual


# ---------------------------------------------------------------- GPU: graph replay vs eager

needs_gpu = pytest.mark.skipif(
    not torch.cuda.is_available() or __import__("importlib").util.find_spec("flash_attn") is None,
    reason="CUDA graphs and flash_attn_with_kvcache need a GPU")


def tiny_qwen3():
    from transformers import Qwen3Config, Qwen3ForCausalLM
    from modified.transformers.modify_forward import wrap_evict_attn_forward
    wrap_evict_attn_forward("qwen3")
    torch.manual_seed(0)
    cfg = Qwen3Config(vocab_size=256, hidden_size=128, intermediate_size=256, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, head_dim=32,
                      max_position_embeddings=1024, attn_implementation="flash_attention_2")
    return Qwen3ForCausalLM(cfg).to("cuda", torch.bfloat16).eval()


def teacher_forced(model, tokens, prompt_len, mode, graphed, shrink_at=None):
    """Logits at every position of tokens [B, T]; rows 1.. are dropped at step shrink_at."""
    from modified.transformers.cache_utils import EvictCache
    from cuda_graph import GraphedDecode
    from vase import USES_N_LARGE, USES_SMOOTH
    torch.manual_seed(1)  # eviction's own randomness
    cache = EvictCache(config=model.config, token_budget=64, residual_length=16, eviction_mode=mode,
                       rkv_lambda=None, smooth=mode in USES_SMOOTH, verbose=False,
                       n_large=16 if mode in USES_N_LARGE else -1,
                       host_cache_len=True, device_q_pos=graphed)
    decoder = GraphedDecode(model, cache) if graphed else None
    out, rows = [], torch.arange(tokens.shape[0], device="cuda")
    with torch.no_grad():
        for t in range(prompt_len, tokens.shape[1]):
            if t == shrink_at:
                rows = rows[:1]
                cache.batch_select_indices(torch.tensor([0], device="cuda"))
            inp = tokens[rows, :prompt_len] if t == prompt_len else tokens[rows, t - 1:t]
            mask = torch.ones_like(tokens[rows, :prompt_len])
            if decoder:
                logits = decoder(inp, mask if t == prompt_len else None)
            else:
                logits = model(inp, attention_mask=mask if t == prompt_len else None, past_key_values=cache,
                               use_cache=True, logits_to_keep=1).logits
            out.append(logits[0, -1].float().clone())  # row 0 is kept through the shrink
    return torch.stack(out), decoder


@needs_gpu
@pytest.mark.parametrize("mode", ["range_sink_sample_attn", "cur_resample_gauss"])
def test_graph_replay_matches_eager_through_eviction_and_shrink(mode):
    model = tiny_qwen3()
    g = torch.Generator().manual_seed(2)
    prompt_len, total = 20, 260  # budget 64, residual 16: several evictions; shrink midway
    tokens = torch.randint(0, 256, (3, total), generator=g).cuda()
    eager, _ = teacher_forced(model, tokens, prompt_len, mode, graphed=False, shrink_at=150)
    graphed, decoder = teacher_forced(model, tokens, prompt_len, mode, graphed=True, shrink_at=150)
    assert decoder.graph is not None and decoder.graph_batch == 1  # recaptured after the shrink
    assert torch.equal(eager, graphed)
