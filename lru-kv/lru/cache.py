"""LRU KV cache: evict the token whose last meaningful use is oldest."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import List, Optional

import torch

POLICIES = ("lru", "recent", "random")


@dataclass
class LRUConfig:
    budget: Optional[int] = None   # tokens per KV head per layer; None = no eviction
    keep_first: int = 0            # never evict the first N tokens (attention sinks)
    policy: str = "lru"            # "recent" and "random" are reference policies
    seed: int = 0                  # for policy="random"

    def __post_init__(self):
        if self.policy not in POLICIES:
            raise ValueError(f"unknown policy {self.policy!r}, choose from {POLICIES}")
        if self.keep_first < 0:
            raise ValueError("keep_first must be >= 0")
        if self.budget is not None and self.budget <= self.keep_first:
            raise ValueError(f"budget {self.budget} must exceed keep_first {self.keep_first}")


class _Layer:
    """Per-layer cache state."""
    __slots__ = ("k", "v", "pos", "last_used", "evicted", "stale_sum", "never_used")

    def __init__(self):
        self.k: Optional[torch.Tensor] = None          # (b, Hkv, n, d)
        self.v: Optional[torch.Tensor] = None          # (b, Hkv, n, d)
        self.pos: Optional[torch.Tensor] = None        # (b, Hkv, n) token positions
        self.last_used: Optional[torch.Tensor] = None  # (b, Hkv, n) newest query that used it
        self.evicted = 0
        self.stale_sum = 0.0    # summed (current_pos - last_used) over evicted tokens
        self.never_used = 0     # evicted tokens never used after arrival


class LRUCache:
    """Budgeted KV cache for one batch. Plain tensors, no HF Cache dependency."""

    def __init__(self, num_layers: int, num_heads: int, num_kv_heads: int,
                 head_dim: int, cfg: LRUConfig):
        self.cfg = cfg
        self.num_layers = num_layers
        self.num_kv_heads = num_kv_heads
        self.groups = num_heads // num_kv_heads
        self.head_dim = head_dim
        self.layers = [_Layer() for _ in range(num_layers)]
        self.peak_tokens = 0     # most tokens any head held at once
        self.peak_bytes = 0
        self.evict_s = 0.0
        self._rng = None

    # ---------------------------------------------------------------- write
    def append(self, i: int, k: torch.Tensor, v: torch.Tensor, positions: torch.Tensor):
        """Add new keys/values (b, Hkv, L, d) at `positions` (L,). Returns full K, V."""
        st = self.layers[i]
        b, hkv, L, _ = k.shape
        p = positions.view(1, 1, L).expand(b, hkv, L).to(k.device)
        if st.k is None:
            st.k, st.v = k, v
            st.pos = p.clone()
            # a token counts as used when it arrives, since it attends to itself
            st.last_used = p.clone()
        else:
            st.k = torch.cat([st.k, k], dim=2)
            st.v = torch.cat([st.v, v], dim=2)
            st.pos = torch.cat([st.pos, p], dim=2)
            st.last_used = torch.cat([st.last_used, p.clone()], dim=2)
        self.peak_tokens = max(self.peak_tokens, st.k.shape[2])
        self.peak_bytes = max(self.peak_bytes, self.kv_bytes())
        return st.k, st.v

    def positions(self, i: int) -> torch.Tensor:
        return self.layers[i].pos

    def touch(self, i: int, used_at: torch.Tensor):
        """Record newest query position that used each token. used_at: (b, Hkv, n), -1 = unused."""
        st = self.layers[i]
        st.last_used = torch.maximum(st.last_used, used_at)

    # ---------------------------------------------------------------- evict
    def maybe_evict(self, i: int, current_pos: int):
        """Drop tokens until the layer holds at most `budget` per head."""
        st = self.layers[i]
        if self.cfg.budget is None or st.k is None:
            return
        n = st.k.shape[2]
        if n <= self.cfg.budget:
            return
        self._evict(st, n - self.cfg.budget, current_pos)

    def _scores(self, st: _Layer) -> torch.Tensor:
        """Lower score is evicted first."""
        if self.cfg.policy == "lru":
            # position breaks ties between tokens last used at the same step
            return st.last_used.float() + st.pos.float() * 1e-6
        if self.cfg.policy == "recent":
            return st.pos.float()
        if self._rng is None:
            self._rng = torch.Generator(device=st.k.device).manual_seed(self.cfg.seed)
        return torch.rand(st.pos.shape, device=st.k.device, generator=self._rng)

    @torch.no_grad()
    def _evict(self, st: _Layer, drop: int, current_pos: int):
        t0 = time.perf_counter()
        b, hkv, n, d = st.k.shape
        scores = self._scores(st)
        if self.cfg.keep_first:
            scores = scores.masked_fill(st.pos < self.cfg.keep_first, float("inf"))

        keep = n - drop
        idx = torch.topk(scores, k=keep, dim=-1).indices
        idx, _ = torch.sort(idx, dim=-1)                     # keep temporal order

        dropped = torch.ones_like(scores, dtype=torch.bool).scatter(-1, idx, False)
        st.evicted += int(dropped.sum())
        st.stale_sum += float((current_pos - st.last_used)[dropped].sum())
        st.never_used += int((st.last_used == st.pos)[dropped].sum())

        gather = idx.unsqueeze(-1).expand(b, hkv, keep, d)
        st.k = torch.gather(st.k, 2, gather).contiguous()
        st.v = torch.gather(st.v, 2, gather).contiguous()
        st.pos = torch.gather(st.pos, 2, idx).contiguous()
        st.last_used = torch.gather(st.last_used, 2, idx).contiguous()
        if st.k.device.type == "cuda":
            torch.cuda.synchronize()
        self.evict_s += time.perf_counter() - t0

    # ---------------------------------------------------------------- stats
    def kv_tokens(self) -> List[int]:
        return [0 if st.k is None else st.k.shape[2] for st in self.layers]

    def kv_bytes(self) -> int:
        return sum(st.k.numel() * st.k.element_size() * 2
                   for st in self.layers if st.k is not None)

    def evicted(self) -> int:
        return sum(st.evicted for st in self.layers)

    def mean_staleness(self) -> Optional[float]:
        """Average steps since last use, over evicted tokens. High = LRU is confident."""
        n = self.evicted()
        return sum(st.stale_sum for st in self.layers) / n if n else None

    def never_used_share(self) -> Optional[float]:
        """Share of evicted tokens never attended to after they arrived."""
        n = self.evicted()
        return sum(st.never_used for st in self.layers) / n if n else None

    def kept_by_position(self, total: int, bins: int = 10) -> Optional[List[float]]:
        """Share of tokens still cached in each tenth of the sequence."""
        if not self.evicted():
            return None
        kept = torch.zeros(bins, dtype=torch.long)
        capacity = torch.bincount(torch.arange(total) * bins // total, minlength=bins)
        slots = 0
        for st in self.layers:
            b = (st.pos.flatten().cpu() * bins // total).clamp(max=bins - 1)
            kept += torch.bincount(b, minlength=bins)
            slots += st.pos.shape[0] * st.pos.shape[1]
        return [round(x, 4) for x in (kept / (capacity * slots).clamp(min=1)).tolist()]
