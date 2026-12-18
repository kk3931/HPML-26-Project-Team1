#!/usr/bin/env python3
"""
The hand-written forward pass and Algorithm 2 against independent calculations: Hugging Face's own
model on tiny random weights (CPU, offline, fp32), and brute-force loops that share no code with cache.py.
"""
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from check_real_model import compare_choice_logits  # noqa: E402
from scissorhands.cache import ScissorhandsCache, ScissorhandsConfig, min_budget  # noqa: E402
from scissorhands.energy import EnergyMeter  # noqa: E402
from scissorhands.model import ScissorhandsLM  # noqa: E402
from test_cache import _FakeZeus, _NoTok  # noqa: E402

VOCAB = 512
SETUPS = ["qwen2-kv2", "qwen2-mha", "qwen3-kv2", "llama-mha", "llama-kv2", "mistral-kv2", "mistral-mha"]


def tiny(setup):
    import transformers as T
    arch, heads = setup.split("-")
    common = dict(vocab_size=VOCAB, hidden_size=128, intermediate_size=256, num_hidden_layers=3, num_attention_heads=8,
                  num_key_value_heads=8 if heads == "mha" else 2, max_position_embeddings=4096)
    config, cls = {"qwen2": (T.Qwen2Config, T.Qwen2ForCausalLM), "qwen3": (T.Qwen3Config, T.Qwen3ForCausalLM),
                   "llama": (T.LlamaConfig, T.LlamaForCausalLM), "mistral": (T.MistralConfig, T.MistralForCausalLM)}[arch]
    torch.manual_seed(0)
    model = cls(config(**common)).to(dtype=torch.float32).eval()
    return model, ScissorhandsLM(model, _NoTok())


def prompt(T, seed=1):
    return torch.randint(0, VOCAB, (1, T), generator=torch.Generator().manual_seed(seed))


# ---------------------------------------------------------------- forward pass vs Hugging Face
@pytest.mark.parametrize("chunk", [1, 7, 64, 300])
@pytest.mark.parametrize("setup", SETUPS)
def test_logits_match_hugging_face(setup, chunk):
    model, lm = tiny(setup)
    ids = prompt(300)
    with torch.no_grad():
        ref = model(ids).logits[0, -1]
    cache = lm.new_cache(ScissorhandsConfig(budget=None))
    for s in range(0, ids.shape[1], chunk):
        mine = lm._forward(ids[:, s:s + chunk], s, cache)[0]
    assert (mine - ref).abs().max() < 1e-5 * (ref.max() - ref.min())


@pytest.mark.parametrize("setup", SETUPS)
def test_greedy_output_matches_hugging_face(setup):
    model, lm = tiny(setup)
    ids = prompt(120)
    with torch.no_grad():
        ref = model.generate(ids, max_new_tokens=40, do_sample=False, pad_token_id=0, eos_token_id=None,
                             use_cache=True)[0, ids.shape[1]:].tolist()
    mine, _, _ = lm.generate(ids, ScissorhandsConfig(budget=None), max_new_tokens=40, prefill_chunk=32)
    assert mine == ref


@pytest.mark.parametrize("setup", ["qwen2-kv2", "llama-mha"])
def test_budget_above_length_matches_hugging_face(setup):
    model, lm = tiny(setup)
    ids = prompt(120)
    with torch.no_grad():
        ref = model.generate(ids, max_new_tokens=20, do_sample=False, pad_token_id=0, eos_token_id=None,
                             use_cache=True)[0, ids.shape[1]:].tolist()
    mine, _, st = lm.generate(ids, ScissorhandsConfig(budget=500), max_new_tokens=20, prefill_chunk=32)
    assert mine == ref and st.compressions == 0


def test_real_model_check_agrees_on_a_tiny_model():
    model, lm = tiny("qwen2-kv2")
    r = compare_choice_logits(model, lm, prompt(300), [65, 66, 67, 68], chunk=64)
    assert r["same_answer"]
    assert r["max_error"] < 1e-3
    assert len(r["mine"]) == len(r["hf"]) == 4


def test_fp32_attention_changes_nothing_when_already_fp32():
    model, lm = tiny("qwen2-kv2")
    ids = prompt(200)
    plain = lm.new_cache(ScissorhandsConfig(budget=None))
    flagged = ScissorhandsLM(model, _NoTok(), fp32_attention=True)
    both = flagged.new_cache(ScissorhandsConfig(budget=None))
    assert torch.equal(lm._forward(ids, 0, plain), flagged._forward(ids, 0, both))


# ---------------------------------------------------------------- _attend vs brute force
def brute_attend(q, k, v, L, g):
    """Plain loops: each query sees every cached key, and chunk keys only up to itself."""
    H, _, d = q.shape[1:]
    n = k.shape[2]
    out = torch.zeros_like(q)
    for h in range(H):
        kv_head = h // g
        for i in range(L):
            visible = n - L + i + 1
            scores = torch.tensor([float(q[0, h, i] @ k[0, kv_head, j]) for j in range(visible)]) * d ** -0.5
            weights = torch.softmax(scores, dim=0)
            out[0, h, i] = sum(weights[j] * v[0, kv_head, j] for j in range(visible))
    return out


@pytest.mark.parametrize("L", [1, 5])
@pytest.mark.parametrize("setup,g", [("qwen2-kv2", 4), ("qwen2-mha", 1)])
def test_attend_matches_brute_force(setup, g, L):
    _, lm = tiny(setup)
    torch.manual_seed(3)
    H, Hkv, n, d = lm.H, lm.Hkv, 12, lm.d
    q, k, v = torch.randn(1, H, L, d), torch.randn(1, Hkv, n, d), torch.randn(1, Hkv, n, d)
    assert lm._attend(q, k, v, L).allclose(brute_attend(q, k, v, L, g), atol=1e-5)


# ---------------------------------------------------------------- importance counts vs brute force
def brute_counts(st, g, d):
    """For each query, in loops: softmax over the keys at or before its position, count scores below 1/t."""
    b, hkv, n, _ = st.k.shape
    counts = torch.zeros(b, hkv, n)
    for h in range(st.q_hist.shape[1]):
        kv = h // g
        for c in range(st.q_hist.shape[2]):
            visible = [j for j in range(n) if st.pos[0, kv, j] <= st.q_pos[c]]
            scores = torch.stack([st.q_hist[0, h, c] @ st.k[0, kv, j] for j in visible]) * d ** -0.5
            probs = torch.softmax(scores, dim=0)
            for j, p in zip(visible, probs):
                counts[0, kv, j] += float(p < 1.0 / len(visible))
    return counts


def filled_cache(H=8, Hkv=2, d=16, n=60, budget=40, w=25, score_chunk=128, **cfg):
    torch.manual_seed(5)
    c = ScissorhandsCache(1, H, Hkv, d, ScissorhandsConfig(budget=budget, history_window=w, recent_window=5,
                                                           score_chunk=score_chunk, **cfg))
    pos = torch.arange(n)
    c.append(0, torch.randn(1, Hkv, n, d), torch.randn(1, Hkv, n, d), pos)
    c.record_queries(0, torch.randn(1, H, n, d), pos)
    return c


@pytest.mark.parametrize("H,Hkv", [(8, 2), (8, 8), (4, 1)])
def test_counts_match_brute_force(H, Hkv):
    c = filled_cache(H, Hkv)
    assert torch.equal(c._low_score_counts(c.layers[0]), brute_counts(c.layers[0], H // Hkv, 16))


def test_counts_match_brute_force_after_earlier_evictions():
    c = filled_cache()
    c.maybe_compress(0, current_pos=59)
    st = c.layers[0]
    assert st.n_compressions == 1
    pos = torch.arange(60, 90)
    c.append(0, torch.randn(1, 2, 30, 16), torch.randn(1, 2, 30, 16), pos)
    c.record_queries(0, torch.randn(1, 8, 30, 16), pos)
    assert not torch.equal(st.pos[0, 0], st.pos[0, 1])  # heads evict independently, so this tests alignment too
    assert torch.equal(c._low_score_counts(st), brute_counts(st, 4, 16))


def test_score_chunk_only_changes_memory_not_counts():
    a, b = filled_cache(score_chunk=128), filled_cache(score_chunk=3)
    assert torch.equal(a._low_score_counts(a.layers[0]), b._low_score_counts(b.layers[0]))


def test_compress_evicts_the_tokens_with_the_most_low_scores():
    c = filled_cache()
    st = c.layers[0]
    counts = brute_counts(st, 4, 16)
    recent = st.pos > 59 - 5
    c.maybe_compress(0, current_pos=59)
    for head in range(2):
        kept = set(st.pos[0, head].tolist())
        worst_kept = max(float(counts[0, head, p]) for p in kept if not recent[0, head, p])
        best_evicted = min(float(counts[0, head, p]) for p in range(60) if p not in kept)
        assert worst_kept <= best_evicted


# ---------------------------------------------------------------- alignment after eviction
def test_keys_values_and_positions_stay_aligned_and_in_order():
    n, d = 80, 4
    pos = torch.arange(n)
    code = pos.float().view(1, 1, n, 1).expand(1, 2, n, d)
    c = ScissorhandsCache(1, 8, 2, d, ScissorhandsConfig(budget=40, history_window=20, recent_window=5))
    c.append(0, code.clone(), code.clone() * 2, pos)
    torch.manual_seed(0)
    c.record_queries(0, torch.randn(1, 8, n, d), pos)
    c.maybe_compress(0, current_pos=n - 1)
    st = c.layers[0]
    assert st.k.shape == st.v.shape and st.k.shape[:3] == st.pos.shape
    assert st.k[0, :, :, 0].equal(st.pos[0].float())
    assert st.v[0, :, :, 0].equal(2 * st.pos[0].float())
    assert all((st.pos[0, h, 1:] > st.pos[0, h, :-1]).all() for h in range(2))


@pytest.mark.parametrize("setup", ["qwen2-kv2", "qwen3-kv2", "llama-mha"])
def test_first_layer_cache_matches_a_full_run_after_real_eviction(setup):
    """Layer 0's keys and values depend only on the embeddings and RoPE, not on what was evicted, so each
    kept token must hold exactly what a full cache holds at that position."""
    _, lm = tiny(setup)
    ids = prompt(400)
    full, small = lm.new_cache(ScissorhandsConfig(budget=None)), lm.new_cache(ScissorhandsConfig(budget=64, history_window=48))
    for s in range(0, 400, 32):
        lm._forward(ids[:, s:s + 32], s, full)
        lm._forward(ids[:, s:s + 32], s, small)
    f, st = full.layers[0], small.layers[0]
    assert st.n_compressions > 0
    for h in range(st.pos.shape[1]):
        positions = st.pos[0, h]
        assert st.k[0, h].equal(f.k[0, h, positions])
        assert st.v[0, h].equal(f.v[0, h, positions])


# ---------------------------------------------------------------- budget validation
@pytest.mark.parametrize("recent", [0, 1, 5, 10, 30])
@pytest.mark.parametrize("frac", [0.25, 0.5, 0.75])
def test_smallest_valid_budget_keeps_the_recent_window_and_the_next_one_down_is_refused(recent, frac):
    B = min_budget(recent, frac)
    if B > 1:
        with pytest.raises(ValueError):
            ScissorhandsConfig(budget=B - 1, recent_window=recent, drop_frac=frac)
    n, d = B + 1, 4
    c = ScissorhandsCache(1, 4, 2, d, ScissorhandsConfig(budget=B, recent_window=recent, drop_frac=frac, history_window=8))
    torch.manual_seed(0)
    pos = torch.arange(n)
    c.append(0, torch.randn(1, 2, n, d), torch.randn(1, 2, n, d), pos)
    c.record_queries(0, torch.randn(1, 4, n, d), pos)
    c.maybe_compress(0, current_pos=n - 1)
    for h in range(2):
        assert set(range(n - recent, n)) <= set(c.layers[0].pos[0, h].tolist())


@pytest.mark.parametrize("bad", [dict(budget=0), dict(budget=12), dict(budget=100, drop_frac=1.0), dict(budget=100, drop_frac=0.0),
                                 dict(policy="nope"), dict(score_chunk=0), dict(history_window=0), dict(recent_window=-1)])
def test_bad_settings_are_refused(bad):
    with pytest.raises(ValueError):
        ScissorhandsConfig(**bad)


# ---------------------------------------------------------------- memory accounting
def test_peak_memory_of_a_full_cache_is_exactly_the_full_size():
    _, lm = tiny("qwen2-kv2")
    _, _, st = lm.generate(prompt(200), ScissorhandsConfig(budget=None), max_new_tokens=5, prefill_chunk=32)
    assert st.peak_cache_mb == pytest.approx(st.full_kv_mb, rel=0.03)  # the last token isn't stored
    assert st.q_hist_mb == 0


def test_peak_memory_counts_the_stored_queries():
    _, lm = tiny("qwen2-kv2")
    cfg = ScissorhandsConfig(budget=64, history_window=48)
    _, _, st = lm.generate(prompt(400), cfg, max_new_tokens=0, prefill_chunk=32)
    # 3 layers x 8 query heads x 48 queries x 16 dims x 4 bytes
    assert st.q_hist_mb == pytest.approx(3 * 8 * 48 * 16 * 4 / 2**20)
    assert st.peak_cache_mb > st.q_hist_mb
    # the KV alone can't exceed (B + chunk) tokens in every layer
    assert st.peak_cache_mb <= st.q_hist_mb + 3 * 2 * 2 * (64 + 32) * 16 * 4 / 2**20


def test_same_total_budget_reports_similar_memory_under_either_layer_schedule():
    _, lm = tiny("qwen2-kv2")
    ids = prompt(800)
    peak = {s: lm.generate(ids, ScissorhandsConfig(budget=128, history_window=48, layer_schedule=s), max_new_tokens=0,
                           prefill_chunk=32)[2].peak_cache_mb for s in ("uniform", "linear")}
    assert peak["linear"] == pytest.approx(peak["uniform"], rel=0.15)


# ---------------------------------------------------------------- baselines and diagnostics
def test_recent_policy_keeps_exactly_the_newest_tokens():
    c = filled_cache(policy="recent")
    assert c.layers[0].q_hist is None  # no scoring, so no stored queries
    c.maybe_compress(0, current_pos=59)
    assert c.layers[0].pos[0, 0].tolist() == list(range(20, 60))  # m = 20 dropped from n = 60


def test_random_policy_is_reproducible_and_keeps_the_recent_window():
    a, b = filled_cache(policy="random"), filled_cache(policy="random")
    a.maybe_compress(0, current_pos=59)
    b.maybe_compress(0, current_pos=59)
    assert a.layers[0].pos.equal(b.layers[0].pos)
    assert set(range(55, 60)) <= set(a.layers[0].pos[0, 0].tolist())
    assert a.layers[0].pos[0, 0].tolist() != list(range(20, 60))


def test_tie_share_counts_evictions_decided_arbitrarily():
    d, n = 4, 60
    pos = torch.arange(n)
    c = ScissorhandsCache(1, 4, 2, d, ScissorhandsConfig(budget=40, history_window=20, recent_window=5))
    c.append(0, torch.ones(1, 2, n, d), torch.ones(1, 2, n, d), pos)  # identical keys: every score equal
    c.record_queries(0, torch.ones(1, 4, n, d), pos)
    c.maybe_compress(0, current_pos=n - 1)
    assert c.tie_share() is not None and c.tie_share() > 0.5


def test_tie_share_is_zero_when_counts_are_all_different():
    c = filled_cache(policy="recent")
    c.maybe_compress(0, current_pos=59)
    assert c.tie_share() == 0.0
    assert ScissorhandsCache(1, 8, 2, 16, ScissorhandsConfig(budget=None)).tie_share() is None


def test_kept_by_position_reports_what_survived():
    c = filled_cache(policy="recent")
    assert c.kept_by_position(60) is None  # nothing evicted yet
    c.maybe_compress(0, current_pos=59)
    kept = c.kept_by_position(60, bins=3)
    n_kept = c.layers[0].pos.shape[2]
    assert sum(kept) * 20 == pytest.approx(n_kept)
    assert kept[0] <= kept[1] <= kept[2] == 1.0


def test_kept_by_position_is_in_the_row_stats():
    _, lm = tiny("qwen2-kv2")
    _, _, st = lm.generate(prompt(400), ScissorhandsConfig(budget=64, history_window=48), max_new_tokens=0, prefill_chunk=32)
    assert len(st.kept_by_position) == 10 and all(0 <= x <= 1 for x in st.kept_by_position)
    assert st.evict_tie_share is not None and st.compress_s > 0
    _, _, st = lm.generate(prompt(100), ScissorhandsConfig(budget=None), max_new_tokens=0, prefill_chunk=32)
    assert st.kept_by_position is None and st.evict_tie_share is None


def test_needle_seen_is_reported_after_prefill_and_at_the_end():
    _, lm = tiny("qwen2-kv2")
    # full cache: the needle stays in every head through decoding
    _, _, st = lm.generate(prompt(200), ScissorhandsConfig(budget=None), max_new_tokens=4, prefill_chunk=32,
                           watch_positions=[10, 11])
    assert st.needle_seen == 1.0 and st.needle_seen_end == 1.0
    # budget: decoding keeps evicting, so the end share is never above the share after prefill
    # (an evicted token never comes back)
    _, _, st = lm.generate(prompt(400), ScissorhandsConfig(budget=64, history_window=48), max_new_tokens=80,
                           prefill_chunk=32, watch_positions=[10, 11])
    assert 0 <= st.needle_seen_end <= st.needle_seen <= 1
    _, _, st = lm.generate(prompt(100), ScissorhandsConfig(budget=None), max_new_tokens=2, prefill_chunk=32)
    assert st.needle_seen is None and st.needle_seen_end is None


# ---------------------------------------------------------------- choice mode
def test_choice_logits_have_four_values_and_the_highest_is_the_answer():
    _, lm = tiny("qwen2-kv2")
    choice_ids = [65, 66, 67, 68]
    for seed in range(5):
        _, choice, st = lm.generate(prompt(50, seed), ScissorhandsConfig(budget=None), prefill_chunk=16,
                                    choice_token_ids=choice_ids)
        assert len(st.choice_logits) == 4
        assert max(range(4), key=lambda i: st.choice_logits[i]) == choice


def test_generate_mode_has_no_choice_logits():
    _, lm = tiny("qwen2-kv2")
    assert lm.generate(prompt(50), ScissorhandsConfig(budget=None), max_new_tokens=2)[2].choice_logits is None


def test_choice_mode_measures_no_decode_energy_but_generate_mode_does():
    _, lm = tiny("qwen2-kv2")
    meter = EnergyMeter(enabled=False)
    meter.monitor, meter.idle_w = _FakeZeus(100.0), 30.0
    _, _, st = lm.generate(prompt(50), ScissorhandsConfig(budget=None), prefill_chunk=16,
                           choice_token_ids=[65, 66, 67, 68], meter=meter)
    assert st.energy_decode_j is None and st.energy_total_j > 0 and st.energy_prefill_j > 0
    assert not meter._open
    _, _, st = lm.generate(prompt(50), ScissorhandsConfig(budget=None), prefill_chunk=16, max_new_tokens=2, meter=meter)
    assert st.energy_decode_j is not None and not meter._open


def test_mistral_sliding_window_is_refused_past_the_window_only():
    import transformers as T
    common = dict(vocab_size=VOCAB, hidden_size=64, intermediate_size=128, num_hidden_layers=1,
                  num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=256)
    torch.manual_seed(0)
    lm = ScissorhandsLM(T.MistralForCausalLM(T.MistralConfig(sliding_window=16, **common)).eval(), _NoTok())
    lm._forward(prompt(16), 0, lm.new_cache(ScissorhandsConfig(budget=None)))  # within the window: fine
    with pytest.raises(ValueError, match="sliding window"):
        lm._forward(prompt(17), 0, lm.new_cache(ScissorhandsConfig(budget=None)))
    # Qwen2 records a window it doesn't use unless use_sliding_window is set
    qwen = ScissorhandsLM(T.Qwen2ForCausalLM(T.Qwen2Config(sliding_window=16, use_sliding_window=False,
                                                           **common)).eval(), _NoTok())
    qwen._forward(prompt(40), 0, qwen.new_cache(ScissorhandsConfig(budget=None)))
