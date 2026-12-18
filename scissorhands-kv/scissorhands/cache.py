"""
Scissorhands budgeted KV cache (Liu et al., 2023, arXiv:2305.17118).

Implements Algorithm 1 (inference under a fixed KV budget B) and Algorithm 2
(compress KV cache) from the paper, per layer and per KV head:

  * Every KV head of every layer stores at most B tokens (+ one in-flight chunk).
  * When a head's cache exceeds B, we drop m tokens (m = drop_frac * B, paper uses 0.5B).
  * Which tokens to drop: over the last `w` query positions (history window, paper
    uses w=400) we count how many times each cached token received an attention
    score below the "average mixing" threshold 1/t (t = number of keys that query
    could see).  Tokens with the MOST low-score counts are dropped -- i.e. we keep
    the tokens that kept being important (persistence of importance hypothesis).
  * The `r` most recent tokens (paper uses r=10) are never dropped because there
    is not yet enough evidence about their importance.
  * Not in the paper: `keep_first` and `protect` exempt chosen positions (attention
    sinks, the question) from eviction under every policy, and `normalize_scores`
    scores each token by the share of the queries that could see it, not the count.

Following the paper's "Overhead Tradeoff" paragraph, the importance counts are
computed at compression time by re-running attention for the stored last-w query
vectors against the current cache. Compression only runs every ~m steps, so the
extra compute is amortised.

With GQA models one KV head is shared by several query heads; the low-score counts
of all query heads in a group are summed, and eviction happens per KV head.

Static mode (make_static, for decode replayed from a CUDA graph; model.py) keeps every layer in
buffers that don't move: a graph replays kernels on fixed addresses and can't read the host. Each
layer holds B + 1 slots (a full cache grows by STATIC_GROW, and the graph is then recaptured),
writes each new token at a slot index kept on the GPU, and masks the slots past it. The stored
queries become a ring of w slots (unused ones at position -1, which no key is visible to). Eviction
then rewrites the buffers in place, and runs after the step's forward, which gives the same result
as compressing each layer inside the pass: a layer's compression only touches that layer.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import List, Optional, Tuple

import torch

POLICIES = ("scissorhands", "random", "recent")


def min_budget(recent_window: int, drop_frac: float) -> int:
    """Smallest B for which compressing can never evict one of the r most recent tokens.

    The cache compresses as soon as it holds B + 1 tokens, keeping B + 1 - m of them."""
    B = max(1, recent_window)
    while B + 1 - max(1, int(drop_frac * B)) < recent_window:
        B += 1
    return B


@dataclass
class ScissorhandsConfig:
    budget: Optional[int] = None      # B tokens per KV head per layer; None = full cache (no eviction)
    history_window: int = 400         # w
    recent_window: int = 10           # r
    drop_frac: float = 0.5            # m = drop_frac * B
    layer_schedule: str = "uniform"   # "uniform" | "linear" (more budget to later layers, paper Sec 4.1)
    linear_skew: float = 0.5          # for "linear": first layer gets (1-skew)*B, last layer (1+skew)*B
    score_chunk: int = 128            # history queries processed per block when scoring (memory knob)
    policy: str = "scissorhands"      # which tokens to evict; "random" and "recent" (keep-last-B) are baselines
    seed: int = 0                     # for policy="random"
    keep_first: int = 0               # the first N tokens of the sequence are never evicted (attention sinks)
    protect: Tuple[int, ...] = ()     # these token positions are never evicted either (e.g. the question)
    # Not in the paper: score a token by the SHARE of the history queries that could see it which gave it a
    # low score, not the count. Counts favour new tokens, which fewer of the stored queries could see.
    normalize_scores: bool = False

    def __post_init__(self):
        if self.policy not in POLICIES:
            raise ValueError(f"unknown policy {self.policy!r}; choose from {POLICIES}")
        if not 0 < self.drop_frac < 1:
            raise ValueError(f"drop_frac must be between 0 and 1, got {self.drop_frac}")
        if self.recent_window < 0 or self.history_window < 1 or self.score_chunk < 1 or self.keep_first < 0:
            raise ValueError("need recent_window >= 0, history_window >= 1, score_chunk >= 1 and keep_first >= 0")
        self.protect = tuple(sorted({int(p) for p in self.protect}))
        if any(p < 0 for p in self.protect):
            raise ValueError("protected positions must be >= 0")
        floor = self.floor()
        if self.budget is not None and self.budget < floor:
            raise ValueError(f"budget {self.budget} can't keep the {self.recent_window} most recent, "
                             f"{self.keep_first} first and {len(self.protect)} protected tokens at "
                             f"drop_frac={self.drop_frac}; the minimum is {floor}")

    def floor(self) -> int:
        """Smallest budget that always has room for the recent, first and protected tokens."""
        return min_budget(self.recent_window + self.keep_first + len(self.protect), self.drop_frac)


GROW = 256  # spare token slots a layer's buffers get when they grow, so decoding doesn't copy every step
STATIC_GROW = 512  # static mode, full cache: slots added when a layer fills up (each costs a graph recapture)


class _LayerState:
    __slots__ = ("kbuf", "vbuf", "pbuf", "n", "q_hist", "q_pos", "budget", "n_compressions", "evicted", "tied",
                 "static", "n_dev", "slots", "q_next", "q_count")

    def __init__(self, budget: Optional[int]):
        # k, v, pos below are the first n slots of these buffers, which have room to grow
        self.kbuf: Optional[torch.Tensor] = None    # (b, Hkv, capacity, d)
        self.vbuf: Optional[torch.Tensor] = None    # (b, Hkv, capacity, d)
        self.pbuf: Optional[torch.Tensor] = None    # (b, Hkv, capacity) original token positions (int64)
        self.n = 0
        self.q_hist: Optional[torch.Tensor] = None  # (b, H, <=w, d) last w post-RoPE queries
        self.q_pos: Optional[torch.Tensor] = None   # (<=w,) their positions
        self.budget = budget
        self.n_compressions = 0
        self.evicted = 0                            # tokens evicted, summed over heads
        self.tied = 0                               # of those, how many tied with the worst token kept
        # static mode (ScissorhandsCache.make_static)
        self.static = False
        self.n_dev: Optional[torch.Tensor] = None   # (1,) n on the GPU: the slot the next token is written to
        self.slots: Optional[torch.Tensor] = None   # (capacity,) 0..capacity-1, to mask the slots past n
        self.q_next: Optional[torch.Tensor] = None  # (1,) ring slot the next query is written to
        self.q_count = 0                            # queries stored so far (the ring holds min(q_count, w))

    @property
    def k(self) -> Optional[torch.Tensor]:          # (b, Hkv, n, d)
        return None if self.kbuf is None else self.kbuf[:, :, :self.n]

    @property
    def v(self) -> Optional[torch.Tensor]:          # (b, Hkv, n, d)
        return None if self.vbuf is None else self.vbuf[:, :, :self.n]

    @property
    def pos(self) -> Optional[torch.Tensor]:        # (b, Hkv, n)
        return None if self.pbuf is None else self.pbuf[:, :, :self.n]

    def replace(self, k, v, pos):
        """Hold exactly these tensors (e.g. the tokens a compression kept); the next append regrows.
        In static mode they're copied into the start of the existing buffers instead."""
        if self.static:
            n = k.shape[2]
            self.kbuf[:, :, :n], self.vbuf[:, :, :n], self.pbuf[:, :, :n] = k, v, pos
            self.n = n
            self.n_dev.fill_(n)
            return
        self.kbuf, self.vbuf, self.pbuf, self.n = k, v, pos, k.shape[2]

    def resize(self, capacity: int):
        """Static mode: move to buffers of `capacity` slots (the first n kept), so a graph must be recaptured."""
        n = self.n
        b, hkv, _, d = self.kbuf.shape
        # zeros, not empty: a masked slot gets weight 0, and 0 * NaN in uninitialised memory is still NaN
        kbuf, vbuf = self.kbuf.new_zeros(b, hkv, capacity, d), self.vbuf.new_zeros(b, hkv, capacity, self.vbuf.shape[3])
        pbuf = self.pbuf.new_full((b, hkv, capacity), -1)
        kbuf[:, :, :n], vbuf[:, :, :n], pbuf[:, :, :n] = self.k, self.v, self.pos
        self.kbuf, self.vbuf, self.pbuf = kbuf, vbuf, pbuf
        self.slots = torch.arange(capacity, device=kbuf.device)

    def append(self, k, v, pos):
        n, L = self.n, k.shape[2]
        if self.kbuf is None or n + L > self.kbuf.shape[2]:
            b, hkv, _, d = k.shape
            cap = n + L + GROW
            kbuf, vbuf = k.new_empty(b, hkv, cap, d), v.new_empty(b, hkv, cap, v.shape[3])
            pbuf = pos.new_empty(b, hkv, cap)
            if n:
                kbuf[:, :, :n], vbuf[:, :, :n], pbuf[:, :, :n] = self.k, self.v, self.pos
            self.kbuf, self.vbuf, self.pbuf = kbuf, vbuf, pbuf
        assert not self.static, "static mode writes with append_static"
        self.kbuf[:, :, n:n + L], self.vbuf[:, :, n:n + L], self.pbuf[:, :, n:n + L] = k, v, pos
        self.n = n + L


class ScissorhandsCache:
    """KV cache for one sequence batch. Pure tensors, no dependence on HF Cache classes."""

    def __init__(self, num_layers: int, num_heads: int, num_kv_heads: int, head_dim: int,
                 cfg: ScissorhandsConfig):
        self.cfg = cfg
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.groups = num_heads // num_kv_heads
        self.head_dim = head_dim
        self.scale = head_dim ** -0.5
        self.layers: List[_LayerState] = [_LayerState(b) for b in self._layer_budgets()]
        self.peak_tokens = 0  # max tokens held by any head at any moment (incl. in-flight chunk)
        self.attended_tokens = 0  # tokens per head the latest forward pass attended over (max over layers)
        self.attended_pos: List[Optional[torch.Tensor]] = [None] * num_layers  # their positions, per layer
        self.peak_bytes = 0   # max bytes held at any moment: KV + stored queries, summed over layers
        self.compress_s = 0.0  # time spent in Algorithm 2
        self._rng = None

    # ------------------------------------------------------------------ budgets
    def _layer_budgets(self) -> List[Optional[int]]:
        B, L = self.cfg.budget, self.num_layers
        if B is None:
            return [None] * L
        if self.cfg.layer_schedule == "uniform" or L == 1:
            return [int(B)] * L
        if self.cfg.layer_schedule == "linear":
            # Same total memory as uniform, but later layers (lower persistence ratio) get more.
            s = self.cfg.linear_skew
            raw = [(1 - s) + 2 * s * i / (L - 1) for i in range(L)]
            floor = self.cfg.floor()
            return [max(floor, int(round(B * x))) for x in raw]
        raise ValueError(f"unknown layer_schedule {self.cfg.layer_schedule}")

    # ------------------------------------------------------------------ write path
    def append(self, layer_idx: int, k: torch.Tensor, v: torch.Tensor, positions: torch.Tensor):
        """Append new keys/values (b, Hkv, L, d) at absolute `positions` (L,). Returns full K, V."""
        st = self.layers[layer_idx]
        b, hkv, L, _ = k.shape
        p = positions.view(1, 1, L).expand(b, hkv, L).to(k.device)
        st.append(k, v, p)
        self.peak_tokens = max(self.peak_tokens, st.n)
        # What this forward pass attends over: attention runs on the K, V returned here, before
        # maybe_compress cuts them, so the cache left afterwards can be much smaller than this.
        self.attended_tokens = st.n if layer_idx == 0 else max(self.attended_tokens, st.n)
        # A view of this pass's slots: later appends write only past them, and compression and growth
        # move the layer to new buffers, so it keeps showing this pass's positions.
        self.attended_pos[layer_idx] = st.pos
        self.peak_bytes = max(self.peak_bytes, self.kv_bytes() + self.q_bytes())
        return st.k, st.v

    def record_queries(self, layer_idx: int, q: torch.Tensor, positions: torch.Tensor):
        """Keep the last w post-RoPE queries (b, H, L, d) for importance scoring."""
        st = self.layers[layer_idx]
        if st.budget is None or self.cfg.policy != "scissorhands":
            return
        assert not st.static, "static mode records with append_static"
        w = self.cfg.history_window
        q = q[:, :, -w:].detach()
        positions = positions[-w:].to(q.device)
        if st.q_hist is None:
            st.q_hist, st.q_pos = q, positions.clone()
        else:
            st.q_hist = torch.cat([st.q_hist, q], dim=2)[:, :, -w:]
            st.q_pos = torch.cat([st.q_pos, positions])[-w:]
        self.peak_bytes = max(self.peak_bytes, self.kv_bytes() + self.q_bytes())

    def maybe_compress(self, layer_idx: int, current_pos: int):
        """Algorithm 1: if n > B, run Algorithm 2 so that n <= B."""
        st = self.layers[layer_idx]
        if st.budget is None or st.k is None:
            return
        n = st.k.shape[2]
        if n <= st.budget:
            return
        m = max(1, int(self.cfg.drop_frac * st.budget))
        drop = max(m, n - st.budget)          # chunked prefill may overshoot by more than m
        if st.static:  # compression rewrites the buffers attended_pos is a view of
            self.attended_pos[layer_idx] = st.pos.clone()
        self._compress(st, drop, current_pos)

    # ------------------------------------------------------------------ static mode (CUDA graph decode)
    def records_queries(self, st: _LayerState) -> bool:
        return st.budget is not None and self.cfg.policy == "scissorhands"

    def make_static(self):
        """Move every layer to fixed buffers (see the module docstring). Call after prefill."""
        w = self.cfg.history_window
        for st in self.layers:
            if st.static:
                continue
            st.static = True
            st.n_dev = torch.tensor([st.n], device=st.kbuf.device)
            st.resize(st.budget + 1 if st.budget is not None else st.n + STATIC_GROW)
            if self.records_queries(st):
                b, H, l, d = st.q_hist.shape
                ring = st.q_hist.new_zeros(b, H, w, d)
                ring_pos = st.q_pos.new_full((w,), -1)
                ring[:, :, :l], ring_pos[:l] = st.q_hist, st.q_pos
                st.q_hist, st.q_pos, st.q_count = ring, ring_pos, l
                st.q_next = torch.tensor([l % w], device=ring.device)

    def grow_static(self) -> bool:
        """Before a static step: give a full layer STATIC_GROW more slots. True if any buffer moved."""
        moved = False
        for st in self.layers:
            if st.n + 1 > st.kbuf.shape[2]:
                assert st.budget is None, "a budgeted layer compresses before it fills its B + 1 slots"
                st.resize(st.n + 1 + STATIC_GROW)
                moved = True
        return moved

    def append_static(self, layer_idx: int, k, v, q, pos):
        """One decode token (k, v: (b, Hkv, 1, d); q: (b, H, 1, d); pos: (1,) on the GPU), with no host
        reads or host state, so a CUDA graph can replay it. Returns the whole K, V buffers and a
        (capacity,) mask of the slots in use, this token's included. Host counters: after_static_step."""
        st = self.layers[layer_idx]
        b, hkv = k.shape[:2]
        st.kbuf.index_copy_(2, st.n_dev, k)
        st.vbuf.index_copy_(2, st.n_dev, v)
        st.pbuf.index_copy_(2, st.n_dev, pos.view(1, 1, 1).expand(b, hkv, 1))
        valid = st.slots <= st.n_dev
        st.n_dev.add_(1)
        if self.records_queries(st):
            st.q_hist.index_copy_(2, st.q_next, q.detach())
            st.q_pos.index_copy_(0, st.q_next, pos)
            st.q_next.add_(1).remainder_(self.cfg.history_window)
        return st.kbuf, st.vbuf, valid

    def after_static_step(self, current_pos: int):
        """The host side of a static step: advance the counters, then compress the layers over budget,
        in layer order as the eager pass does (so peak_bytes sees the same states).

        peak_bytes is kept with running totals: every layer holds the same (b, Hkv, d) per token,
        so kv_bytes() + q_bytes() is (tokens held) x per-token bytes, updated as each layer changes.
        Calling them for every layer would rescan all layers per layer, L^2 Python steps per token,
        which can take as long as the graphed step itself. The totals are the same integers."""
        w = self.cfg.history_window
        st0 = self.layers[0]
        kv_unit = 2 * st0.kbuf[:, :, :1].numel() * st0.kbuf.element_size()
        kv = sum(st.n for st in self.layers) * kv_unit
        q, q_unit = 0, 0
        for st in self.layers:
            if self.records_queries(st):
                q_unit = st.q_hist[:, :, :1].numel() * st.q_hist.element_size()
                q += min(st.q_count, w) * q_unit
        for i, st in enumerate(self.layers):
            st.n += 1
            kv += kv_unit
            if self.records_queries(st):
                if st.q_count < w:
                    q += q_unit
                st.q_count += 1
            self.peak_tokens = max(self.peak_tokens, st.n)
            self.attended_tokens = st.n if i == 0 else max(self.attended_tokens, st.n)
            self.attended_pos[i] = st.pos
            self.peak_bytes = max(self.peak_bytes, kv + q)
            before = st.n
            self.maybe_compress(i, current_pos)
            kv -= (before - st.n) * kv_unit

    def would_compress(self) -> bool:
        """Whether the next static step compresses some layer (it reaches B + 1 tokens)."""
        return any(st.budget is not None and st.n + 1 > st.budget for st in self.layers)

    def snapshot(self):
        """The host-side stats a static step changes, for rollback()."""
        return self.peak_tokens, self.attended_tokens, self.peak_bytes, list(self.attended_pos)

    def rollback(self, steps: int, snap):
        """Undo the last `steps` static steps, none of which compressed (the caller makes sure): the
        layers forget their last tokens and stored queries, and the stats return to `snap`, taken
        before the first of them. The slots past n are masked, so what was written there is inert.
        The ring slots those queries overwrote are lost, so nothing may compress after this."""
        w = self.cfg.history_window
        for st in self.layers:
            st.n -= steps
            st.n_dev.fill_(st.n)
            if self.records_queries(st):
                st.q_count -= steps
                st.q_next.fill_(st.q_count % w)
        self.peak_tokens, self.attended_tokens, self.peak_bytes, pos = snap
        self.attended_pos = list(pos)

    # ------------------------------------------------------------------ Algorithm 2
    @torch.no_grad()
    def _low_score_counts(self, st: _LayerState) -> torch.Tensor:
        """(b, Hkv, n): how often each cached token scored below 1/t over the last w queries."""
        b, hkv, n, d = st.k.shape
        g = self.groups
        importance = torch.zeros(b, hkv, n, device=st.k.device, dtype=torch.float32)
        seen_by = torch.zeros(b, hkv, n, device=st.k.device, dtype=torch.float32)

        q_all = st.q_hist  # (b, H, w, d)
        qp_all = st.q_pos  # (w,)
        kf = st.k.float()
        for s in range(0, q_all.shape[2], self.cfg.score_chunk):
            q = q_all[:, :, s:s + self.cfg.score_chunk].float()       # (b, H, c, d)
            qp = qp_all[s:s + self.cfg.score_chunk]                  # (c,)
            c = q.shape[2]
            q = q.view(b, hkv, g, c, d)
            logits = torch.einsum("bhgcd,bhnd->bhgcn", q, kf) * self.scale
            # causal validity: query at position p may only see keys with position <= p
            valid = st.pos[:, :, None, None, :] <= qp.view(1, 1, 1, c, 1)  # (b,hkv,1,c,n)
            logits = logits.masked_fill(~valid, float("-inf"))
            probs = torch.softmax(logits, dim=-1)
            n_valid = valid.sum(-1, keepdim=True).clamp(min=1)               # t for the 1/t threshold
            low = (probs < (1.0 / n_valid)) & valid                          # "alpha_i < 1/t"
            importance += low.sum(dim=(2, 3)).float()                       # counter of low-score events
            if self.cfg.normalize_scores:
                seen_by += valid.sum(dim=(2, 3)).float() * g                # query heads that could see it
        if self.cfg.normalize_scores:
            return importance / seen_by.clamp(min=1)
        return importance

    def _eviction_scores(self, st: _LayerState) -> torch.Tensor:
        """(b, Hkv, n): the tokens with the highest scores are evicted first."""
        if self.cfg.policy == "scissorhands":
            return self._low_score_counts(st)
        if self.cfg.policy == "recent":
            return -st.pos.float()  # oldest first, i.e. keep the last B
        if self._rng is None:
            self._rng = torch.Generator(device=st.k.device).manual_seed(self.cfg.seed)
        return torch.rand(st.pos.shape, device=st.k.device, generator=self._rng)

    @torch.no_grad()
    def _compress(self, st: _LayerState, drop: int, current_pos: int):
        t0 = time.perf_counter()
        b, hkv, n, d = st.k.shape
        scores = self._eviction_scores(st)

        # Never evict the r most recent tokens, nor the first keep_first tokens of the sequence.
        protected = st.pos > (current_pos - self.cfg.recent_window)
        if self.cfg.keep_first:
            protected |= st.pos < self.cfg.keep_first
        if self.cfg.protect:
            protected |= torch.isin(st.pos, torch.tensor(self.cfg.protect, device=st.pos.device))
        scores = scores.masked_fill(protected, float("-inf"))

        # Keep the (n - drop) tokens with the lowest scores (FEWEST low-score counts).
        keep = n - drop
        top = torch.topk(-scores, k=keep, dim=-1)                    # smallest counts
        kept = torch.zeros_like(scores, dtype=torch.bool).scatter(-1, top.indices, True)
        st.tied += int(((scores == -top.values[..., -1:]) & ~kept).sum())
        st.evicted += int((~kept).sum())
        keep_idx, _ = torch.sort(top.indices, dim=-1)                # preserve temporal order
        idx = keep_idx.unsqueeze(-1).expand(b, hkv, keep, d)
        st.replace(torch.gather(st.k, 2, idx), torch.gather(st.v, 2, idx), torch.gather(st.pos, 2, keep_idx))
        st.n_compressions += 1
        if st.k.device.type == "cuda":
            torch.cuda.synchronize()
        self.compress_s += time.perf_counter() - t0

    # ------------------------------------------------------------------ stats
    def kv_tokens(self) -> List[int]:
        return [0 if st.k is None else st.k.shape[2] for st in self.layers]

    def kv_bytes(self) -> int:
        tot = 0
        for st in self.layers:  # tokens held, not the spare slots (at most GROW per layer) kept for growth
            if st.k is not None:
                tot += st.k.numel() * st.k.element_size() * 2
        return tot

    def q_bytes(self) -> int:
        """Stored queries, which exist only for scoring but take memory just as the KV does."""
        tot = 0
        for st in self.layers:
            if st.q_hist is not None:  # static mode: count the ring's filled slots, not its size
                rows = min(st.q_count, st.q_hist.shape[2]) if st.static else st.q_hist.shape[2]
                tot += st.q_hist[:, :, :rows].numel() * st.q_hist.element_size()
        return tot

    def compressions(self) -> int:
        return sum(st.n_compressions for st in self.layers)

    def tie_share(self) -> Optional[float]:
        """Share of evicted tokens that tied with the worst token kept, so their eviction was arbitrary."""
        evicted = sum(st.evicted for st in self.layers)
        return sum(st.tied for st in self.layers) / evicted if evicted else None

    def seen_share(self, positions: List[int]) -> Optional[float]:
        """Share of (layer, KV head) pairs whose latest forward pass attended over every one of `positions`.
        After prefill in choice mode, that pass is the one that produced the answer."""
        if not positions or any(p is None for p in self.attended_pos):
            return None
        want = torch.tensor(positions)
        hit = total = 0
        for p in self.attended_pos:
            p = p.cpu()
            present = (p[..., None] == want).any(dim=-2).all(dim=-1)  # (b, Hkv)
            hit += int(present.sum())
            total += present.numel()
        return hit / total

    def kept_by_position(self, total: int, bins: int = 10) -> Optional[List[float]]:
        """Share of tokens still cached in each of `bins` equal slices of the sequence, over all
        layers and heads. None if nothing was evicted."""
        if not any(st.n_compressions for st in self.layers):
            return None
        kept = torch.zeros(bins, dtype=torch.long)
        capacity = torch.bincount(torch.arange(total) * bins // total, minlength=bins)
        slots = 0
        for st in self.layers:
            kept += torch.bincount((st.pos.flatten().cpu() * bins // total).clamp(max=bins - 1), minlength=bins)
            slots += st.pos.shape[0] * st.pos.shape[1]
        return [round(x, 4) for x in (kept / (capacity * slots).clamp(min=1)).tolist()]
