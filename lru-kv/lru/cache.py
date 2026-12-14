"""LRU KV cache: evict the token whose last meaningful use is oldest.

Batched: every tensor has a leading batch dimension, and all rows hold the same
number of slots. Rows with shorter prompts are left-padded; pad slots have
position -1, are never attended to, are evicted first, and are left out of every
statistic.

No CPU-GPU syncs on the hot path: eviction statistics accumulate in per-row GPU
tensors and are read once, when a row finishes. Syncing in every layer of every
decode step (the old int()/float() reads) cost ~200 syncs per token.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import List, Optional, Union

import torch

POLICIES = ("lru", "recent", "random")


@dataclass
class LRUConfig:
    # tokens per KV head per layer; None = no eviction; a list = one budget per batch row
    budget: Optional[Union[int, List[int]]] = None
    keep_first: int = 0            # never evict the first N tokens (attention sinks)
    policy: str = "lru"            # "recent" and "random" are reference policies
    seed: int = 0                  # for policy="random"
    time_evict: bool = False       # time eviction (forces a sync per call; off for measured runs)
    # batched eviction: let a layer grow this many slots past the budget, then cut it
    # back to the budget in one go. 0 = evict whenever the budget is exceeded.
    evict_slack: int = 0
    # span pooling (SnapKV): max-pool LRU scores over this many neighbouring slots,
    # so the tokens of one fact are kept or dropped together. 0 or 1 = off; odd.
    pool: int = 0
    # question-aware scoring: before each prefill eviction, protect this share of
    # the budget for the tokens the question attends to most. 0 = off. Needs
    # question_len: how many tokens at the end of each prompt are the question
    # (an int, or one per batch row).
    question_share: float = 0.0
    question_len: Optional[Union[int, List[int]]] = None

    def __post_init__(self):
        if self.policy not in POLICIES:
            raise ValueError(f"unknown policy {self.policy!r}, choose from {POLICIES}")
        if self.keep_first < 0:
            raise ValueError("keep_first must be >= 0")
        if self.evict_slack < 0:
            raise ValueError("evict_slack must be >= 0")
        if self.pool < 0 or (self.pool > 1 and self.pool % 2 == 0):
            raise ValueError("pool must be 0, 1 or an odd window size")
        if not 0.0 <= self.question_share <= 1.0:
            raise ValueError("question_share must be in [0, 1]")
        budgets = self.budget if isinstance(self.budget, (list, tuple)) else [self.budget]
        for bud in budgets:
            if bud is not None and bud <= self.keep_first:
                raise ValueError(f"budget {bud} must exceed keep_first {self.keep_first}")


class _Layer:
    """Per-layer cache state."""
    __slots__ = ("k", "v", "pos", "last_used")

    def __init__(self):
        self.k: Optional[torch.Tensor] = None          # (b, Hkv, n, d)
        self.v: Optional[torch.Tensor] = None          # (b, Hkv, n, d)
        self.pos: Optional[torch.Tensor] = None        # (b, Hkv, n) token positions, -1 = pad
        self.last_used: Optional[torch.Tensor] = None  # (b, Hkv, n) newest query that used it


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
        self.peak_tokens = 0     # most slots any head held at once
        self.peak_bytes = 0
        self.evict_s: Optional[float] = 0.0 if cfg.time_evict else None
        self._rng = None
        # budgets: one shared int, or one per row (a list); rows keep max(budget) slots
        # and slots past a row's own budget are marked empty (position -1)
        bud = cfg.budget
        self._row_budget = list(bud) if isinstance(bud, (list, tuple)) else None
        self._bmin = min(self._row_budget) if self._row_budget else bud
        self._bmax = max(self._row_budget) if self._row_budget else bud
        self._row_budget_t = None    # the same, as a GPU tensor (built on first use)
        # per-row statistics, summed over layers and heads, kept on the GPU
        self._evicted = None     # (b,) evicted real tokens
        self._stale = None       # (b,) summed steps since last use at eviction
        self._never = None       # (b,) evicted tokens never used after arrival

    # ---------------------------------------------------------------- write
    def append(self, i: int, k: torch.Tensor, v: torch.Tensor, positions: torch.Tensor):
        """Add keys/values (b, Hkv, L, d) at `positions`, (L,) shared or (b, L) per row.

        Returns the full K, V.
        """
        st = self.layers[i]
        b, hkv, L, _ = k.shape
        positions = positions.to(k.device)
        if positions.dim() == 1:
            p = positions.view(1, 1, L).expand(b, hkv, L)
        else:
            p = positions.view(b, 1, L).expand(b, hkv, L)
        if st.k is None:
            st.k, st.v = k, v
            st.pos = p.clone()
            # a token counts as used when it arrives, since it attends to itself
            st.last_used = p.clone().float()
        else:
            st.k = torch.cat([st.k, k], dim=2)
            st.v = torch.cat([st.v, v], dim=2)
            st.pos = torch.cat([st.pos, p], dim=2)
            st.last_used = torch.cat([st.last_used, p.float()], dim=2)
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
    def maybe_evict(self, i: int, current_pos: Union[int, torch.Tensor]):
        """Drop slots until the layer holds at most `budget` per head.

        With evict_slack > 0 nothing happens until the layer holds more than
        max(budget) + slack slots; then it is cut back to the budget at once.
        """
        if not self.will_evict(i):
            return
        st = self.layers[i]
        self._evict(st, min(st.k.shape[2], self._bmax), current_pos)

    def will_evict(self, i: int) -> bool:
        """Whether maybe_evict(i) would evict now."""
        st = self.layers[i]
        if self._bmin is None or st.k is None:
            return False
        slack = self.cfg.evict_slack
        return st.k.shape[2] > (self._bmax + slack if slack else self._bmin)

    @torch.no_grad()
    def protect(self, i: int, mass: torch.Tensor, current_pos: torch.Tensor):
        """Mark the tokens with the most question attention as used now.

        mass: (b, Hkv, n) question attention per slot. Per row, the top
        question_share * budget slots get last_used = current + 1, so LRU keeps
        them through this eviction (and they age normally afterwards).
        """
        st = self.layers[i]
        b, hkv, n = mass.shape
        share = self.cfg.question_share
        top_n = min(n, int(self._bmax * share))          # most slots any row protects
        if top_n == 0:
            return
        # each row protects share * its own budget slots
        per_row = (self._budgets(b, mass.device).float() * share).floor().view(b, 1, 1)
        mass = mass.masked_fill(st.pos < 0, float("-inf"))   # never protect pads
        top = mass.topk(top_n, dim=-1).indices                # best first
        in_share = torch.arange(top_n, device=mass.device).view(1, 1, top_n) < per_row
        chosen = torch.zeros_like(st.pos, dtype=torch.bool)
        chosen.scatter_(-1, top, in_share.expand(b, hkv, top_n))
        chosen &= st.pos >= 0
        now = current_pos.to(mass.device).float().view(b, 1, 1) + 1.0
        st.last_used = torch.where(chosen, now.expand_as(st.last_used), st.last_used)

    def _budgets(self, b: int, device) -> torch.Tensor:
        """Each row's budget as a (b,) tensor."""
        if self._row_budget is None:
            return torch.full((b,), self._bmax, device=device, dtype=torch.long)
        if self._row_budget_t is None:
            self._row_budget_t = torch.tensor(self._row_budget, device=device)
        return self._row_budget_t

    def pooled(self, x: torch.Tensor) -> torch.Tensor:
        """Max over a window of neighbouring slots (span pooling); x: (b, Hkv, n)."""
        k = self.cfg.pool
        if k <= 1 or x.shape[-1] < 2:
            return x
        b, h, n = x.shape
        y = torch.nn.functional.max_pool1d(x.reshape(b * h, 1, n).float(), k, stride=1,
                                           padding=k // 2)
        return y.view(b, h, n).to(x.dtype)

    # integer scores, so ties are broken exactly the same way on every machine
    _LOW = -(1 << 62)     # pads and blanked slots: evicted first
    _HIGH = 1 << 62       # attention sinks: never evicted

    def _scores(self, st: _Layer) -> torch.Tensor:
        """Lower score is evicted first. int64 for lru/recent, float for random."""
        if self.cfg.policy == "random":
            if self._rng is None:
                self._rng = torch.Generator(device=st.k.device).manual_seed(self.cfg.seed)
            s = torch.rand(st.pos.shape, device=st.k.device, generator=self._rng)
            return s.masked_fill(st.pos < 0, float("-inf"))
        if self.cfg.policy == "lru":
            # last use first, then position: the newer of two tokens last used at
            # the same step stays. Exact in int64 (a float sum rounds the tiebreak
            # away and leaves ties to topk, which breaks them differently per machine).
            lu = st.last_used
            if self.cfg.pool > 1:   # a slot next to a recently used one counts as used then
                lu = self.pooled(lu.masked_fill(st.pos < 0, -1.0))
            s = lu.long() * (1 << 22) + st.pos
        else:
            s = st.pos.clone()
        return s.masked_fill(st.pos < 0, self._LOW)          # pads go first

    def _ensure_stats(self, b: int, device):
        if self._evicted is None:
            z = lambda: torch.zeros(b, device=device)
            self._evicted, self._stale, self._never = z(), z(), z()

    def _real_sums(self, pos, last_used, cur):
        """Per-row count, summed staleness and never-used count of real tokens."""
        real = pos >= 0
        realf = real.float()
        return (realf.sum(dim=(1, 2)),
                ((cur - last_used) * realf).sum(dim=(1, 2)),
                ((last_used == pos.float()) & real).float().sum(dim=(1, 2)))

    @torch.no_grad()
    def _evict(self, st: _Layer, keep: int, current_pos):
        """Keep `keep` slots per head; rows with a smaller own budget blank the rest."""
        t0 = None
        if self.cfg.time_evict:
            if st.k.device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
        b, hkv, n, d = st.k.shape
        self._ensure_stats(b, st.k.device)
        if isinstance(current_pos, torch.Tensor):
            cur = current_pos.to(st.k.device).float().view(b, 1, 1)
        else:
            cur = float(current_pos)
        before = self._real_sums(st.pos, st.last_used, cur)

        scores = self._scores(st)
        if self.cfg.keep_first:
            sink = (st.pos >= 0) & (st.pos < self.cfg.keep_first)
            top = float("inf") if scores.is_floating_point() else self._HIGH
            scores = scores.masked_fill(sink, top)
        idx = torch.topk(scores, k=keep, dim=-1).indices     # best first
        blank = None
        if self._row_budget is not None:
            rank = torch.arange(keep, device=st.k.device).view(1, 1, keep)
            blank = (rank >= self._budgets(b, st.k.device).view(b, 1, 1)).expand(b, hkv, keep)
        order = idx.argsort(dim=-1)                          # back to temporal order
        idx = idx.gather(-1, order)
        if blank is not None:
            blank = blank.gather(-1, order)

        gather = idx.unsqueeze(-1).expand(b, hkv, keep, d)
        st.k = torch.gather(st.k, 2, gather).contiguous()
        st.v = torch.gather(st.v, 2, gather).contiguous()
        st.pos = torch.gather(st.pos, 2, idx).contiguous()
        st.last_used = torch.gather(st.last_used, 2, idx).contiguous()
        if blank is not None:                                # past this row's budget: empty slot
            st.pos = st.pos.masked_fill(blank, -1)
            st.last_used = st.last_used.masked_fill(blank, -1.0)

        # statistics on the GPU, real tokens only, as before minus after: no sync here
        after = self._real_sums(st.pos, st.last_used, cur)
        self._evicted += before[0] - after[0]
        self._stale += before[1] - after[1]
        self._never += before[2] - after[2]
        if t0 is not None:
            if st.k.device.type == "cuda":
                torch.cuda.synchronize()
            self.evict_s += time.perf_counter() - t0

    # ---------------------------------------------------------------- batch
    def select_rows(self, rows: torch.Tensor):
        """Keep only these batch rows (finished sequences leave the batch)."""
        for st in self.layers:
            if st.k is None:
                continue
            st.k = st.k.index_select(0, rows)
            st.v = st.v.index_select(0, rows)
            st.pos = st.pos.index_select(0, rows)
            st.last_used = st.last_used.index_select(0, rows)
        if self._evicted is not None:
            self._evicted = self._evicted.index_select(0, rows)
            self._stale = self._stale.index_select(0, rows)
            self._never = self._never.index_select(0, rows)
        if self._row_budget is not None:
            keep = rows.tolist()
            self._row_budget = [self._row_budget[r] for r in keep]
            self._bmin, self._bmax = min(self._row_budget), max(self._row_budget)
            self._row_budget_t = None

    # ---------------------------------------------------------------- stats
    def kv_tokens(self) -> List[int]:
        return [0 if st.k is None else st.k.shape[2] for st in self.layers]

    def kv_bytes(self) -> int:
        return sum(st.k.numel() * st.k.element_size() * 2
                   for st in self.layers if st.k is not None)

    def batch_size(self) -> int:
        st = self.layers[0]
        return 0 if st.k is None else st.k.shape[0]

    def row_stats(self, row: int, total: int, bins: int = 10) -> dict:
        """Evicted count, mean staleness, never-used share and kept-by-position for one row.

        Reads from the GPU (a sync), so call it once per finished row.
        """
        if self._evicted is None:
            ev, stale, never = 0.0, 0.0, 0.0
        else:
            ev = float(self._evicted[row])
            stale = float(self._stale[row])
            never = float(self._never[row])
        out = {
            "evicted": int(round(ev)),
            "mean_staleness": (stale / ev) if ev else None,
            "never_used_share": (never / ev) if ev else None,
            "kept_by_position": None,
        }
        if ev and total > 0:
            kept = torch.zeros(bins, dtype=torch.long)
            capacity = torch.bincount(torch.arange(total) * bins // total, minlength=bins)
            for st in self.layers:
                p = st.pos[row].flatten().cpu()
                p = p[p >= 0]
                kept += torch.bincount((p * bins // total).clamp(max=bins - 1), minlength=bins)
            slots = self.num_layers * self.num_kv_heads
            out["kept_by_position"] = [round(x, 4) for x in
                                       (kept / (capacity * slots).clamp(min=1)).tolist()]
        return out

    # whole-batch views, kept for single-sequence callers and tests
    def evicted(self) -> int:
        return 0 if self._evicted is None else int(round(float(self._evicted.sum())))

    def mean_staleness(self) -> Optional[float]:
        n = self.evicted()
        return float(self._stale.sum()) / n if n else None

    def never_used_share(self) -> Optional[float]:
        n = self.evicted()
        return float(self._never.sum()) / n if n else None

    def kept_by_position(self, total: int, bins: int = 10) -> Optional[List[float]]:
        """Share of tokens still cached in each tenth of the sequence (row 0)."""
        return self.row_stats(0, total, bins)["kept_by_position"] if self.evicted() else None
