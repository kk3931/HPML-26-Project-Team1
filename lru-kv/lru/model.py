"""Forward pass and decoding through the LRU cache.

Written by hand against the standard module layout (embed_tokens, layers[i].self_attn,
rotary_emb, mlp) rather than HuggingFace's Cache and mask internals, which change
between releases. Works with Llama 2/3, Qwen2/2.5, Qwen3 and Mistral.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

import torch

from .cache import LRUCache, LRUConfig
from .profiling import region


def _rotate_half(x):
    a, b = x.chunk(2, dim=-1)
    return torch.cat([-b, a], dim=-1)


def _apply_rope(q, k, cos, sin):
    cos, sin = cos.unsqueeze(1), sin.unsqueeze(1)
    return q * cos + _rotate_half(q) * sin, k * cos + _rotate_half(k) * sin


@dataclass
class GenStats:
    prompt_tokens: int = 0
    new_tokens: int = 0
    hit_cap: bool = False         # decode stopped at max_new_tokens, not a stop token
    prefill_s: float = 0.0
    decode_s: float = 0.0
    peak_kv_tokens: int = 0       # most tokens one head held at once
    final_kv_mb: float = 0.0
    evict_s: float = 0.0
    evicted: int = 0
    mean_staleness: Optional[float] = None
    never_used_share: Optional[float] = None
    kept_by_position: Optional[List[float]] = None
    peak_gpu_mb: Optional[float] = None
    # energy, filled in by EnergyMeter
    energy_prefill_j: Optional[float] = None
    energy_decode_j: Optional[float] = None
    energy_total_j: Optional[float] = None
    energy_dynamic_j: Optional[float] = None
    energy_per_token_j: Optional[float] = None
    gpu_idle_w: Optional[float] = None


class LRULM:
    def __init__(self, model, tokenizer, score_chunk: int = 128):
        self.model = model
        self.tok = tokenizer
        self.base = model.model
        self.score_chunk = score_chunk      # queries per block when attending
        cfg = model.config
        self.num_layers = cfg.num_hidden_layers
        self.H = cfg.num_attention_heads
        self.Hkv = getattr(cfg, "num_key_value_heads", None) or self.H
        self.d = getattr(cfg, "head_dim", None) or cfg.hidden_size // self.H
        self.scale = self.d ** -0.5
        self.device = next(model.parameters()).device
        self._phase = "prefill"             # prefixes profiler region names
        if getattr(cfg, "use_sliding_window", False):
            raise ValueError("sliding-window models are not supported")

    # ------------------------------------------------------------- attention
    @torch.no_grad()
    def _attend(self, q, k_all, v_all, kv_pos, q_pos):
        """Attention plus LRU bookkeeping.

        q: (b,H,L,d)  k_all/v_all: (b,Hkv,n,d)  kv_pos: (b,Hkv,n)  q_pos: (L,)
        Returns output (b,H,L,d) and used_at (b,Hkv,n): newest query position that
        gave each cached token more than an even share of attention, else -1.

        Done in query blocks so the (b,Hkv,g,block,n) score tensor stays small.
        """
        b, H, L, d = q.shape
        g = H // self.Hkv
        n = k_all.shape[2]
        kf, vf = k_all.float(), v_all.float()
        out = torch.empty(b, self.Hkv, g, L, d, device=q.device, dtype=torch.float32)
        used_at = torch.full((b, self.Hkv, n), -1.0, device=q.device)

        ph = self._phase
        for s in range(0, L, self.score_chunk):
            e = min(s + self.score_chunk, L)
            with region(f"{ph}/attention"):
                qb = q[:, :, s:e].float().view(b, self.Hkv, g, e - s, d)
                qp = q_pos[s:e]
                logits = torch.einsum("bhgqd,bhnd->bhgqn", qb, kf) * self.scale
                valid = kv_pos[:, :, None, None, :] <= qp.view(1, 1, 1, e - s, 1)
                logits = logits.masked_fill(~valid, float("-inf"))
                probs = torch.softmax(logits, dim=-1)
                out[:, :, :, s:e] = torch.einsum("bhgqn,bhnd->bhgqd", probs, vf)

            # "used" = more attention than an even share over the keys it could see
            with region(f"{ph}/lru_track"):
                t = valid.sum(-1, keepdim=True).clamp(min=1)
                used = (probs >= (1.0 / t)) & valid
                when = torch.where(used, qp.view(1, 1, 1, e - s, 1).float(),
                                   torch.full_like(probs, -1.0))
                used_at = torch.maximum(used_at, when.amax(dim=(2, 3)))

        return out.reshape(b, H, L, d).to(q.dtype), used_at

    @torch.no_grad()
    def _forward(self, input_ids, start_pos, cache: LRUCache):
        """Run tokens [start_pos, start_pos+L). Returns logits at the last position."""
        b, L = input_ids.shape
        positions = torch.arange(start_pos, start_pos + L, device=self.device)
        x = self.base.embed_tokens(input_ids)
        cos, sin = self.base.rotary_emb(x, positions.unsqueeze(0))

        ph = self._phase
        for i, layer in enumerate(self.base.layers):
            attn = layer.self_attn
            with region(f"{ph}/qkv"):
                h = layer.input_layernorm(x)
                q = attn.q_proj(h).view(b, L, self.H, self.d)
                k = attn.k_proj(h).view(b, L, self.Hkv, self.d)
                v = attn.v_proj(h).view(b, L, self.Hkv, self.d).transpose(1, 2)
                if hasattr(attn, "q_norm"):              # Qwen3
                    q, k = attn.q_norm(q), attn.k_norm(k)
                q, k = q.transpose(1, 2), k.transpose(1, 2)
                q, k = _apply_rope(q, k, cos, sin)

            with region(f"{ph}/kv_append"):
                k_all, v_all = cache.append(i, k, v, positions)
            out, used_at = self._attend(q, k_all, v_all, cache.positions(i), positions)
            with region(f"{ph}/lru_track"):
                cache.touch(i, used_at)
            with region(f"{ph}/evict"):
                cache.maybe_evict(i, current_pos=start_pos + L - 1)

            with region(f"{ph}/out_mlp"):
                x = x + attn.o_proj(out.transpose(1, 2).reshape(b, L, self.H * self.d))
                x = x + layer.mlp(layer.post_attention_layernorm(x))

        x = self.base.norm(x[:, -1:])
        return self.model.lm_head(x).float()[:, -1]

    def new_cache(self, cfg: LRUConfig) -> LRUCache:
        return LRUCache(self.num_layers, self.H, self.Hkv, self.d, cfg)

    # ---------------------------------------------------------------- public
    @torch.no_grad()
    def generate(self, input_ids: torch.Tensor, cfg: LRUConfig,
                 max_new_tokens: int = 128, prefill_chunk: int = 512,
                 stop_ids: Optional[List[int]] = None,
                 forced_prefix: Optional[List[int]] = None,
                 choice_token_ids: Optional[List[int]] = None,
                 meter=None, on_step=None):
        """Greedy decoding.

        With choice_token_ids, returns the argmax over those ids right after the
        forced prefix instead of decoding. Prompt goes in as `prefill_chunk` blocks
        so peak KV stays near budget + chunk.
        """
        import time
        meter = meter if (meter is not None and meter.enabled) else None
        input_ids = input_ids.to(self.device)
        if forced_prefix:
            extra = torch.tensor([forced_prefix], device=self.device)
            input_ids = torch.cat([input_ids, extra], dim=1)

        cache = self.new_cache(cfg)
        stats = GenStats(prompt_tokens=input_ids.shape[1])
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()

        # ---- prefill in chunks
        t0 = time.perf_counter()
        if meter:
            meter.start("prefill")
        total = input_ids.shape[1]
        logits = None
        self._phase = "prefill"
        with region("prefill"):
            for s in range(0, total, prefill_chunk):
                chunk = input_ids[:, s:s + prefill_chunk]
                logits = self._forward(chunk, s, cache)
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        stats.prefill_s = time.perf_counter() - t0
        if meter:
            stats.energy_prefill_j = meter.stop("prefill")

        # ---- choice mode: no decoding, just pick the best option token
        if choice_token_ids:
            pick = int(torch.argmax(logits[0, choice_token_ids]).item())
            text = self.tok.decode([choice_token_ids[pick]])
            choice_logits = [float(logits[0, c]) for c in choice_token_ids]
            self._finish(stats, cache, total, meter)
            return text, stats, choice_logits

        # ---- greedy decode
        t0 = time.perf_counter()
        if meter:
            meter.start("decode")
        out_ids: List[int] = []
        pos = total
        stopped = False
        self._phase = "decode"
        if on_step:                         # profiler hook: prefill done
            on_step()
        with region("decode"):
            for _ in range(max_new_tokens):
                nxt = int(torch.argmax(logits[0]).item())
                if stop_ids and nxt in stop_ids:
                    stopped = True
                    break
                out_ids.append(nxt)
                step = torch.tensor([[nxt]], device=self.device)
                logits = self._forward(step, pos, cache)
                pos += 1
                if on_step:                 # profiler hook: one decode step done
                    on_step()
        self._phase = "prefill"
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        stats.decode_s = time.perf_counter() - t0
        if meter:
            stats.energy_decode_j = meter.stop("decode")

        stats.new_tokens = len(out_ids)
        stats.hit_cap = not stopped and len(out_ids) >= max_new_tokens
        self._finish(stats, cache, pos, meter)
        return self.tok.decode(out_ids, skip_special_tokens=True), stats, None

    def _finish(self, stats: GenStats, cache: LRUCache, total: int, meter):
        stats.peak_kv_tokens = cache.peak_tokens
        stats.final_kv_mb = cache.kv_bytes() / 2 ** 20
        stats.evict_s = cache.evict_s
        stats.evicted = cache.evicted()
        stats.mean_staleness = cache.mean_staleness()
        stats.never_used_share = cache.never_used_share()
        stats.kept_by_position = cache.kept_by_position(total)
        if self.device.type == "cuda":
            stats.peak_gpu_mb = torch.cuda.max_memory_allocated() / 2 ** 20
        if meter:
            parts = [stats.energy_prefill_j, stats.energy_decode_j]
            stats.energy_total_j = sum(p for p in parts if p is not None)
            seconds = stats.prefill_s + stats.decode_s
            stats.gpu_idle_w = meter.idle_w
            if meter.idle_w is not None:
                stats.energy_dynamic_j = stats.energy_total_j - meter.idle_w * seconds
            tokens = stats.prompt_tokens + stats.new_tokens
            if tokens:
                stats.energy_per_token_j = stats.energy_total_j / tokens
