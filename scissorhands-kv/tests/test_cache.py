#!/usr/bin/env python3
"""
Sanity tests:
  1. Full-cache custom forward (chunked prefill + decode) matches HF model() logits.
  2. Budget >= sequence length never evicts and gives identical tokens to full cache.
  3. With a small budget, every head stays <= B + chunk at all times, <= B after each step,
     the recent window survives, and generation still runs.
  4. Algorithm 2 keeps "heavy hitter" tokens: a synthetic cache where a few keys align with
     every query must keep those keys after compression.

uv run python tests/test_cache.py --model Qwen/Qwen2.5-0.5B-Instruct --device cpu
"""
import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from scissorhands.cache import ScissorhandsCache, ScissorhandsConfig  # noqa: E402
from scissorhands.model import ScissorhandsLM  # noqa: E402


def test_alg2_keeps_heavy_hitters():
    torch.manual_seed(0)
    b, H, Hkv, d, n = 1, 4, 2, 16, 64
    cfg = ScissorhandsConfig(budget=32, history_window=20, recent_window=4, drop_frac=0.5)
    c = ScissorhandsCache(1, H, Hkv, d, cfg)
    k = torch.randn(b, Hkv, n, d) * 0.1
    heavy = [3, 17, 40]
    direction = torch.randn(d)
    for j in heavy:
        k[:, :, j] = direction * 3
    v = torch.randn(b, Hkv, n, d)
    pos = torch.arange(n)
    c.append(0, k, v, pos)
    q = direction.view(1, 1, 1, d).expand(b, H, n, d) * 3 + torch.randn(b, H, n, d) * 0.1
    c.record_queries(0, q, pos)
    c.maybe_compress(0, current_pos=n - 1)
    kept = c.layers[0].pos[0, 0].tolist()
    assert len(kept) <= 32, len(kept)
    for j in heavy:
        assert j in kept, f"heavy token {j} evicted: {kept}"
    for j in range(n - 4, n):
        assert j in kept, f"recent token {j} evicted"
    print("ok  Algorithm 2 keeps heavy hitters + recent window; kept", len(kept), "of", n)


class _NoTok:
    def decode(self, ids, **_):
        return str(list(ids))


def tiny_random_model(arch):
    """Random-weight tiny model (no download): checks the forward pass, not language quality."""
    from transformers import LlamaConfig, LlamaForCausalLM, Qwen2Config, Qwen2ForCausalLM
    common = dict(vocab_size=512, hidden_size=128, intermediate_size=256, num_hidden_layers=3,
                  num_attention_heads=8, num_key_value_heads=2, max_position_embeddings=4096)
    if arch == "qwen2":
        return Qwen2ForCausalLM(Qwen2Config(**common)), _NoTok()
    return LlamaForCausalLM(LlamaConfig(**common, rope_scaling={"rope_type": "llama3", "factor": 8.0,
                            "low_freq_factor": 1.0, "high_freq_factor": 4.0,
                            "original_max_position_embeddings": 1024})), _NoTok()


class _FakeMeasurement:
    def __init__(self, t, watts):
        self.time, self.gpu_energy, self.cpu_energy, self.dram_energy = t, {0: watts * t}, None, None


class _FakeZeus:
    """Stands in for zeus.monitor.ZeusMonitor: a constant-power GPU (100 W busy)."""
    def __init__(self, watts=100.0):
        import time as _t
        self._t, self.w, self.open = _t, watts, {}

    def begin_window(self, k, sync_execution=True, restart=False):
        assert k not in self.open, f"window {k} already open"
        self.open[k] = self._t.perf_counter()

    def end_window(self, k, sync_execution=True, cancel=False):
        t = self._t.perf_counter() - self.open.pop(k)
        return _FakeMeasurement(t, self.w)


def check_energy_plumbing(lm, ids):
    from scissorhands.energy import EnergyMeter
    off = EnergyMeter(enabled=True, idle_seconds=0)  # no CUDA here -> must degrade to a no-op
    _, _, st = lm.generate(ids, ScissorhandsConfig(budget=96), max_new_tokens=4, prefill_chunk=64, meter=off)
    assert (off.enabled or st.energy_total_j is None)

    m = EnergyMeter(enabled=False)
    m.monitor, m.idle_w = _FakeZeus(100.0), 30.0
    _, _, st = lm.generate(ids, ScissorhandsConfig(budget=96), max_new_tokens=6, prefill_chunk=64, meter=m)
    tot = st.prefill_s + st.decode_s
    assert abs(st.energy_total_j - 100 * tot) / (100 * tot) < 0.05, (st.energy_total_j, tot)
    assert abs(st.energy_prefill_j + st.energy_decode_j - st.energy_total_j) / st.energy_total_j < 0.05
    assert abs(st.energy_dynamic_j - 70 * tot) / (70 * tot) < 0.06
    assert abs(st.energy_per_token_j * (st.prompt_tokens + st.new_tokens) - st.energy_total_j) < 1e-6
    # a crash mid-answer must not leave windows open
    m.begin("answer"); m.begin("prefill"); m.cancel_open()
    assert not m.monitor.open and not m._open
    lm.generate(ids, ScissorhandsConfig(budget=96), max_new_tokens=2, prefill_chunk=64, meter=m)
    print(f"ok  energy windows: prefill {st.energy_prefill_j:.2f}J + decode {st.energy_decode_j:.2f}J "
          f"= {st.energy_total_j:.2f}J; dynamic {st.energy_dynamic_j:.2f}J; no-GPU meter degrades to no-op")


def run_model_tests(model_name, device):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    dtype = torch.float32 if device == "cpu" else torch.float16
    if model_name.startswith("tiny-random-"):
        torch.manual_seed(0)
        model, tok = tiny_random_model(model_name.split("-")[-1])
        model = model.to(device=device, dtype=dtype).eval()
        ids = torch.randint(0, 512, (1, 700), device=device)
    else:
        tok = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype).to(device).eval()
        text = ("The quick brown fox jumps over the lazy dog. " * 40 +
                "Remember: the secret code is 4417. " + "Filler sentence about nothing. " * 40 +
                "Question: what is the secret code? Answer:")
        ids = tok(text, return_tensors="pt").input_ids.to(device)
    lm = ScissorhandsLM(model, tok)
    T = ids.shape[1]

    # 1. logits parity on the full prompt
    with torch.no_grad():
        ref = model(ids).logits[0, -1].float()
    cache = lm.new_cache(ScissorhandsConfig(budget=None))
    with torch.no_grad():
        for s in range(0, T, 64):
            mine = lm._forward(ids[:, s:s + 64], s, cache)[0]
    err = (mine - ref).abs().max().item()
    tol = 1e-3 if dtype == torch.float32 else 0.15
    assert err < tol * max(1.0, ref.abs().max().item()), err
    print(f"ok  full-cache chunked forward matches HF logits (max abs err {err:.2e}, T={T})")

    # 2. budget >= length: identical generations, no compressions
    full, _, _ = lm.generate(ids, ScissorhandsConfig(budget=None), max_new_tokens=12, prefill_chunk=64)
    big, _, st = lm.generate(ids, ScissorhandsConfig(budget=T + 100), max_new_tokens=12, prefill_chunk=64)
    assert full == big and st.compressions == 0
    print("ok  budget >= length reproduces full-cache output:", repr(tok.decode(full)))

    # 3. small budget: eviction happens, bounds hold
    B, chunk = 96, 32
    cfg = ScissorhandsConfig(budget=B, history_window=64, recent_window=10)
    small, _, st = lm.generate(ids, cfg, max_new_tokens=12, prefill_chunk=chunk)
    assert st.compressions > 0
    assert st.peak_kv_tokens_per_head <= B + chunk, st.peak_kv_tokens_per_head
    assert st.final_kv_tokens_per_head <= B + 1, st.final_kv_tokens_per_head
    # Choice mode: the answer comes from the last prefill chunk, which attends before its compression.
    _, _, ch = lm.generate(ids, cfg, prefill_chunk=chunk, choice_token_ids=[1, 2, 3, 4])
    n = seen = 0
    for s in range(0, T, chunk):
        n += min(chunk, T - s)
        seen = n
        if n > B:
            n -= max(int(0.5 * B), n - B)
    assert ch.answer_kv_tokens_per_head == seen and ch.final_kv_tokens_per_head == n, (ch, seen, n)
    assert lm.generate(ids, ScissorhandsConfig(budget=None), prefill_chunk=chunk,
                       choice_token_ids=[1, 2, 3, 4])[2].answer_kv_tokens_per_head == T
    print(f"ok  B={B}: {st.compressions} compressions, peak {st.peak_kv_tokens_per_head} tok/head, "
          f"KV {st.final_kv_mb:.2f}MB vs full {st.full_kv_mb:.2f}MB "
          f"({st.full_kv_mb / st.final_kv_mb:.1f}x) ->", repr(tok.decode(small)))

    # 4. linear layer schedule keeps the same total budget
    c = lm.new_cache(ScissorhandsConfig(budget=B, layer_schedule="linear"))
    budgets = [l.budget for l in c.layers]
    assert abs(sum(budgets) - B * len(budgets)) <= len(budgets) and budgets[0] < budgets[-1]
    print("ok  linear layer schedule:", budgets[0], "->", budgets[-1])

    check_energy_plumbing(lm, ids)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--skip_model", action="store_true")
    a = ap.parse_args()
    test_alg2_keeps_heavy_hitters()
    if not a.skip_model:
        run_model_tests(a.model, a.device)
    print("all tests passed")


# ---- pytest entry points (offline: tiny random-weight models, CPU) --------------------
import pytest  # noqa: E402


@pytest.mark.parametrize("arch", ["qwen2", "llama"])
def test_tiny_models(arch):
    run_model_tests(f"tiny-random-{arch}", "cuda" if torch.cuda.is_available() else "cpu")


@pytest.mark.parametrize("policy", ["scissorhands", "random", "recent"])
def test_keep_first_protects_the_first_tokens_under_every_policy(policy):
    torch.manual_seed(0)
    b, H, Hkv, d, n = 1, 4, 2, 16, 64
    cfg = ScissorhandsConfig(budget=32, history_window=20, recent_window=4, drop_frac=0.5, policy=policy,
                             keep_first=3)
    c = ScissorhandsCache(1, H, Hkv, d, cfg)
    pos = torch.arange(n)
    c.append(0, torch.randn(b, Hkv, n, d), torch.randn(b, Hkv, n, d), pos)
    c.record_queries(0, torch.randn(b, H, n, d), pos)
    c.maybe_compress(0, current_pos=n - 1)
    for h in range(Hkv):
        kept = c.layers[0].pos[0, h].tolist()
        assert len(kept) <= 32 and all(j in kept for j in (0, 1, 2)), (policy, kept)
        assert all(j in kept for j in range(n - 4, n)), (policy, kept)
    if policy == "recent":   # without keep_first, recent eviction drops the start
        c0 = ScissorhandsCache(1, H, Hkv, d, ScissorhandsConfig(budget=32, recent_window=4, policy="recent"))
        c0.append(0, torch.randn(b, Hkv, n, d), torch.randn(b, Hkv, n, d), pos)
        c0.maybe_compress(0, current_pos=n - 1)
        assert 0 not in c0.layers[0].pos[0, 0].tolist()


def test_keep_first_raises_the_budget_floor():
    from scissorhands.cache import min_budget
    with pytest.raises(ValueError):
        ScissorhandsConfig(budget=min_budget(10, 0.5), recent_window=10, keep_first=4)
    ScissorhandsConfig(budget=min_budget(14, 0.5), recent_window=10, keep_first=4)
    with pytest.raises(ValueError):
        ScissorhandsConfig(budget=100, keep_first=-1)


def test_seen_share_reports_what_the_last_pass_attended_over():
    b, H, Hkv, d = 1, 2, 2, 8
    c = ScissorhandsCache(2, H, Hkv, d, ScissorhandsConfig(budget=8, recent_window=2, policy="recent"))
    assert c.seen_share([1]) is None                      # nothing attended yet
    for layer in range(2):
        c.append(layer, torch.randn(b, Hkv, 12, d), torch.randn(b, Hkv, 12, d), torch.arange(12))
    assert c.seen_share([1, 2]) == 1.0                    # the pass saw all 12 before compressing
    for layer in range(2):
        c.maybe_compress(layer, current_pos=11)           # recent keeps 8..11 at most; 1 is gone
        c.append(layer, torch.randn(b, Hkv, 2, d), torch.randn(b, Hkv, 2, d), torch.arange(12, 14))
    assert c.seen_share([1]) == 0.0
    assert c.seen_share([11, 12]) == 1.0
    assert c.seen_share([]) is None


def test_linear_schedule_floor_makes_room_for_keep_first():
    """The early layers of a linear schedule get less than B; they must still fit the protected tokens."""
    from scissorhands.cache import min_budget
    floor = min_budget(10 + 20, 0.5)
    c = ScissorhandsCache(4, 2, 2, 8, ScissorhandsConfig(budget=floor + 2, recent_window=10, keep_first=20,
                                                         layer_schedule="linear"))
    assert min(l.budget for l in c.layers) >= floor


@pytest.mark.parametrize("policy", ["scissorhands", "random", "recent"])
def test_protect_keeps_chosen_positions_under_every_policy(policy):
    torch.manual_seed(0)
    b, H, Hkv, d, n = 1, 4, 2, 16, 64
    keep = (20, 21, 22, 23)
    cfg = ScissorhandsConfig(budget=32, history_window=20, recent_window=4, policy=policy, keep_first=2, protect=keep)
    c = ScissorhandsCache(1, H, Hkv, d, cfg)
    pos = torch.arange(n)
    for _ in range(2):  # protected tokens survive repeated compressions
        c.append(0, torch.randn(b, Hkv, n, d), torch.randn(b, Hkv, n, d), pos)
        c.record_queries(0, torch.randn(b, H, n, d), pos)
        c.maybe_compress(0, current_pos=int(pos[-1]))
        for h in range(Hkv):
            kept = c.layers[0].pos[0, h].tolist()
            assert len(kept) <= 32 and all(j in kept for j in (0, 1, *keep)), (policy, kept)
        pos = pos + n


def test_protect_raises_the_budget_floor():
    from scissorhands.cache import min_budget
    with pytest.raises(ValueError):
        ScissorhandsConfig(budget=min_budget(10, 0.5), recent_window=10, protect=(5, 6, 7))
    cfg = ScissorhandsConfig(budget=min_budget(13, 0.5), recent_window=10, protect=(7, 5, 6, 6))
    assert cfg.protect == (5, 6, 7) and cfg.floor() == min_budget(13, 0.5)
    with pytest.raises(ValueError):
        ScissorhandsConfig(budget=100, protect=(-1,))


def test_normalized_scores_are_counts_over_the_queries_that_could_see_each_token():
    torch.manual_seed(0)
    H, Hkv, d, n = 4, 2, 8, 30
    caches = []
    for norm in (False, True):
        c = ScissorhandsCache(1, H, Hkv, d, ScissorhandsConfig(budget=None, history_window=12, normalize_scores=norm))
        caches.append(c)
    k, v, q = torch.randn(1, Hkv, n, d), torch.randn(1, Hkv, n, d), torch.randn(1, H, n, d)
    pos = torch.arange(n)
    for c in caches:
        c.append(0, k, v, pos)
        st = c.layers[0]
        st.q_hist, st.q_pos = q[:, :, -12:], pos[-12:]  # record_queries skips budget=None
    counts = caches[0]._low_score_counts(caches[0].layers[0])
    share = caches[1]._low_score_counts(caches[1].layers[0])
    seen = torch.tensor([(pos[-12:] >= j).sum().item() * (H // Hkv) for j in range(n)], dtype=torch.float32)
    assert torch.allclose(share, counts / seen.clamp(min=1))
    assert share.max() <= 1


def test_decoding_appends_in_place_until_the_buffer_is_full():
    from scissorhands.cache import GROW
    c = ScissorhandsCache(1, 2, 2, 4, ScissorhandsConfig(budget=None))
    ks = [torch.randn(1, 2, 1, 4) for _ in range(GROW + 2)]
    c.append(0, torch.randn(1, 2, 5, 4), torch.randn(1, 2, 5, 4), torch.arange(5))
    first = c.layers[0].kbuf.data_ptr()
    for i, k in enumerate(ks[:GROW]):
        c.append(0, k, k, torch.tensor([5 + i]))
    assert c.layers[0].kbuf.data_ptr() == first  # no copies while there was room
    for i, k in enumerate(ks[GROW:]):
        c.append(0, k, k, torch.tensor([5 + GROW + i]))
    st = c.layers[0]
    assert st.k.shape[2] == 5 + GROW + 2 and st.pos[0, 0].tolist() == list(range(5 + GROW + 2))
    assert torch.equal(st.k[:, :, 5:], torch.cat(ks, dim=2)) and torch.equal(st.v[:, :, 5:], torch.cat(ks, dim=2))
