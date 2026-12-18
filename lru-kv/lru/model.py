"""Forward pass and decoding through the LRU cache.

Written by hand against the standard module layout (embed_tokens, layers[i].self_attn,
rotary_emb, mlp) rather than HuggingFace's Cache and mask internals, which change
between releases. Works with Llama 2/3, Qwen2/2.5, Qwen3 and Mistral.
"""

from __future__ import annotations

import time
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import List, Optional

import torch

from . import profiling
from .cache import LRUCache, LRUConfig
from .profiling import region


def _rotate_half(x):
    a, b = x.chunk(2, dim=-1)
    return torch.cat([-b, a], dim=-1)


def _apply_rope(q, k, cos, sin):
    cos, sin = cos.unsqueeze(1), sin.unsqueeze(1)
    return q * cos + _rotate_half(q) * sin, k * cos + _rotate_half(k) * sin


def _newest_use(probs, valid, q_pos):
    """Newest query position that gave each cached token an even share or more.

    probs: (b,Hkv,g,L,n)  valid: (b,Hkv,1,L,n)  q_pos: (b,1,1,L,1). Returns (b,Hkv,n),
    -1 = not used. Query heads sharing a KV head see the same keys, so they share one
    threshold: some head is over it exactly when their maximum is. Taking that maximum
    first leaves 1/g of the data for every later step.
    """
    valid, q_pos = valid[:, :, 0], q_pos[:, :, 0].float()
    share = 1.0 / valid.sum(-1, keepdim=True).clamp(min=1)
    used = (probs.amax(dim=2) >= share) & valid
    return torch.where(used, q_pos, -1.0).amax(dim=2)


@dataclass
class GenStats:
    prompt_tokens: int = 0
    new_tokens: int = 0
    hit_cap: bool = False         # decode stopped at max_new_tokens, not a stop token
    batch_size: int = 1           # rows decoded together; time and energy below are the batch's
    prefill_s: float = 0.0
    decode_s: float = 0.0
    peak_kv_tokens: int = 0       # most tokens one head held at once
    final_kv_mb: float = 0.0
    evict_s: Optional[float] = None   # only with LRUConfig(time_evict=True)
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
    def __init__(self, model, tokenizer, score_chunk: int = 128, attn_fp32: bool = False,
                 cuda_graph: bool = False):
        self.model = model
        self.tok = tokenizer
        self.base = model.model
        self.score_chunk = score_chunk      # queries per block when attending
        # Attention matmuls run in the model's dtype (fp16 on the T4: tensor
        # cores, no fp32 copy of the cache per layer); softmax and the LRU "used"
        # test stay fp32. attn_fp32=True restores the all-fp32 path to compare.
        self.attn_fp32 = attn_fp32
        # Decode on a fixed-size cache, one step captured as a CUDA graph and
        # replayed (one launch per token instead of hundreds). Single-row runs
        # with policy lru or recent and no evict_slack; others decode as before.
        # Off the GPU the fixed-size path runs without a graph (for tests).
        self.cuda_graph = cuda_graph
        self._graphs: "OrderedDict[tuple, _DecodeStep]" = OrderedDict()
        cfg = model.config
        self.num_layers = cfg.num_hidden_layers
        self.H = cfg.num_attention_heads
        self.Hkv = getattr(cfg, "num_key_value_heads", None) or self.H
        self.d = getattr(cfg, "head_dim", None) or cfg.hidden_size // self.H
        self.scale = self.d ** -0.5
        self.device = next(model.parameters()).device
        self._phase = "prefill"             # prefixes profiler region names
        self._qq = None                     # question queries per layer, during prefill
        self._qq_pos = None
        if getattr(cfg, "use_sliding_window", False):
            raise ValueError("sliding-window models are not supported")

    # ------------------------------------------------------------- attention
    @torch.no_grad()
    def _attend(self, q, k_all, v_all, kv_pos, q_pos, track=True):
        """Attention plus LRU bookkeeping.

        q: (b,H,L,d)  k_all/v_all: (b,Hkv,n,d)  kv_pos: (b,Hkv,n)  q_pos: (b,L)
        Position -1 marks a pad (left padding in a batch): pad keys are never
        attended to, and pad queries attend uniformly so their (unused) outputs
        stay finite. Returns output (b,H,L,d) and used_at (b,Hkv,n): newest query
        position that gave each cached token more than an even share of
        attention, else -1. used_at is None with track=False (full cache and
        reference policies, which never read it).

        Done in query blocks so the (b,Hkv,g,block,n) score tensor stays small.
        """
        b, H, L, d = q.shape
        g = H // self.Hkv
        n = k_all.shape[2]
        # matmul dtype: the model's (fp16 -> tensor cores), or fp32 when asked
        mm = torch.float32 if self.attn_fp32 else k_all.dtype
        km, vm = k_all.to(mm), v_all.to(mm)          # no copy when already that dtype
        out = torch.empty(b, self.Hkv, g, L, d, device=q.device, dtype=mm)
        used_at = torch.full((b, self.Hkv, n), -1.0, device=q.device) if track else None
        key_ok = (kv_pos >= 0)[:, :, None, None, :]

        ph = self._phase
        for s in range(0, L, self.score_chunk):
            e = min(s + self.score_chunk, L)
            with region(f"{ph}/attention"):
                # scale q before the matmul so fp16 logits stay well inside range
                qb = (q[:, :, s:e].to(mm) * self.scale).view(b, self.Hkv, g, e - s, d)
                qp = q_pos[:, s:e].view(b, 1, 1, e - s, 1)
                logits = torch.einsum("bhgqd,bhnd->bhgqn", qb, km).float()
                valid = (kv_pos[:, :, None, None, :] <= qp) & key_ok
                has_key = valid.any(-1, keepdim=True)          # False only for pad queries
                logits = logits.masked_fill(~valid & has_key, float("-inf"))
                probs = torch.softmax(logits, dim=-1)          # fp32: LRU reads these
                out[:, :, :, s:e] = torch.einsum("bhgqn,bhnd->bhgqd", probs.to(mm), vm)

            if not track:
                continue
            # "used" = more attention than an even share over the keys it could see
            with region(f"{ph}/lru_track"):
                used_at = torch.maximum(used_at, _newest_use(probs, valid, qp))

        return out.reshape(b, H, L, d).to(q.dtype), used_at

    @torch.no_grad()
    def _forward(self, input_ids, start_pos, cache: LRUCache, positions=None, take=None,
                 capture=None):
        """Run one block of tokens. Returns logits at the last column, or at
        column take[r] for each row r when `take` (b,) is given.

        positions: (b, L) per-row positions (-1 = pad). Without it, every row
        uses start_pos .. start_pos+L-1. capture: a list that gets each layer's
        post-RoPE queries (used to record the question's queries).
        """
        b, L = input_ids.shape
        if positions is None:
            positions = torch.arange(start_pos, start_pos + L, device=self.device)
            positions = positions.unsqueeze(0).expand(b, L)
        x = self.base.embed_tokens(input_ids)
        cos, sin = self.base.rotary_emb(x, positions.clamp(min=0))
        current = positions.amax(dim=1).clamp(min=0)      # newest real position per row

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
                if capture is not None:
                    capture.append(q)

            with region(f"{ph}/kv_append"):
                if cache.static:
                    k_all, v_all = cache.static_append(i, k, v, positions)
                else:
                    k_all, v_all = cache.append(i, k, v, positions)
            out, used_at = self._attend(q, k_all, v_all, cache.positions(i), positions,
                                        track=cache.tracks_use)
            if used_at is not None:
                with region(f"{ph}/lru_track"):
                    cache.touch(i, used_at)
            if self._qq is not None and cache.will_evict(i):
                with region(f"{ph}/q_score"):
                    cache.protect(i, self._question_mass(i, cache), current)
            with region(f"{ph}/evict"):
                if cache.static:
                    cache.static_evict(i, current)
                else:
                    cache.maybe_evict(i, current_pos=current)

            with region(f"{ph}/out_mlp"):
                x = x + attn.o_proj(out.transpose(1, 2).reshape(b, L, self.H * self.d))
                x = x + layer.mlp(layer.post_attention_layernorm(x))

        if cache.static:
            cache.static_advance()
        if take is None:
            x = x[:, -1:]
        else:
            x = x.gather(1, take.view(b, 1, 1).expand(b, 1, x.shape[-1]))
        x = self.base.norm(x)
        return self.model.lm_head(x).float()[:, -1]

    @torch.no_grad()
    def _question_mass(self, i: int, cache: LRUCache) -> torch.Tensor:
        """Attention the question's queries give each cached slot of layer i,
        summed over query heads and question tokens (SnapKV's vote), span-pooled.
        Returns (b, Hkv, n)."""
        st = cache.layers[i]
        q, qpos = self._qq[i], self._qq_pos               # (b,H,Lq,d), (b,Lq)
        b, H, Lq, d = q.shape
        g = H // self.Hkv
        mm = torch.float32 if self.attn_fp32 else st.k.dtype
        qb = (q.to(mm) * self.scale).view(b, self.Hkv, g, Lq, d)
        logits = torch.einsum("bhgqd,bhnd->bhgqn", qb, st.k.to(mm)).float()
        qp = qpos.view(b, 1, 1, Lq, 1)
        valid = (st.pos[:, :, None, None, :] >= 0) & (st.pos[:, :, None, None, :] <= qp)
        logits = logits.masked_fill(~valid, float("-inf"))
        probs = torch.softmax(logits, dim=-1).nan_to_num(0.0)   # pad queries: all -inf -> 0
        probs = probs * (qp >= 0)
        return cache.pooled(probs.sum(dim=(2, 3)))

    @torch.no_grad()
    def _record_question(self, rows, lens, cfg: LRUConfig):
        """Run each row's question (its last question_len prompt tokens) alone
        and keep every layer's queries, at the positions the question has in the
        prompt. Short: about a hundred tokens, a throwaway uncapped cache."""
        ql = cfg.question_len
        qls = list(ql) if isinstance(ql, (list, tuple)) else [ql] * len(rows)
        qls = [max(1, min(int(q), n)) for q, n in zip(qls, lens)]
        ids, pos = self._right_pad([s[n - q:n] for s, n, q in zip(rows, lens, qls)],
                                   [n - q for n, q in zip(lens, qls)])
        cap = []
        phase, self._phase = self._phase, "question"
        self._qq = None
        self._forward(ids, 0, self.new_cache(LRUConfig(budget=None)), positions=pos, capture=cap)
        self._phase = phase
        self._qq, self._qq_pos = cap, pos

    # ---------------------------------------------------------- graphed decode
    def _static_decode_ok(self, B: int, cfg: LRUConfig) -> bool:
        return (self.cuda_graph and B == 1 and cfg.policy in ("lru", "recent")
                and not cfg.evict_slack and not isinstance(cfg.budget, (list, tuple))
                and not profiling.ENABLED)       # profiled runs stay eager, region by region

    @torch.no_grad()
    def _decode_static(self, cache: LRUCache, logits, n: int, max_new: int, stop_set, on_step):
        """Greedy decode of one row on the fixed-size cache.

        Picks the same tokens as the eager loop. On the GPU each step is a CUDA
        graph replay; graphs are kept per cache layout and reused across prompts.
        Returns (token ids, stopped, row stats, the cache the decode ended in).
        """
        cache.make_static(extra=max_new + 1)
        on_gpu = self.device.type == "cuda"
        key = cache.static_key()
        step = self._graphs.get(key) if on_gpu else None
        if step is None:
            step = _DecodeStep(self, cache, graph=on_gpu)
            if on_gpu:
                self._graphs[key] = step
                while len(self._graphs) > 4:              # bound the graphs' memory
                    self._graphs.popitem(last=False)
        else:
            step.cache.copy_from(cache)                  # this prompt into the graph's buffers
            self._graphs.move_to_end(key)
        step.pos.fill_(n)

        out: List[int] = []
        stopped = False
        nxt = logits.argmax(-1)
        while True:
            t = int(nxt.item())                          # the one sync per step
            if t in stop_set:
                stopped = True
                break
            if len(out) >= max_new:
                break
            out.append(t)
            step.ids.copy_(nxt.view(1, 1))
            logits = step.run()
            step.pos.add_(1)
            nxt = logits.argmax(-1)
            if on_step:
                on_step()
        return out, stopped, step.cache.row_stats(0, n + len(out)), step.cache

    def _pad_id(self) -> int:
        pad = getattr(self.tok, "pad_token_id", None)
        if pad is None:
            pad = getattr(self.tok, "eos_token_id", None)
        return pad or 0

    def _right_pad(self, pieces, starts):
        """Stack token pieces into a right-padded (B, L) block.

        pieces: 1-D token tensors; starts: the position of each piece's first token.
        Returns ids (pad id after each piece) and positions (-1 after each piece).
        """
        B, L = len(pieces), max(int(p.numel()) for p in pieces)
        ids = torch.full((B, L), self._pad_id(), dtype=torch.long, device=self.device)
        pos = torch.full((B, L), -1, dtype=torch.long, device=self.device)
        for r, (p, s0) in enumerate(zip(pieces, starts)):
            n = int(p.numel())
            ids[r, :n] = p
            pos[r, :n] = torch.arange(s0, s0 + n, device=self.device)
        return ids, pos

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
        """Greedy decoding of one sequence. Returns (text, stats, choice_logits).

        With choice_token_ids, returns the argmax over those ids right after the
        forced prefix instead of decoding. Prompt goes in as `prefill_chunk` blocks
        so peak KV stays near budget + chunk.
        """
        texts, stats, logits = self.generate_batch(
            [input_ids], cfg, max_new_tokens=max_new_tokens, prefill_chunk=prefill_chunk,
            stop_ids=stop_ids, forced_prefix=forced_prefix,
            choice_token_ids=choice_token_ids, meter=meter, on_step=on_step)
        return texts[0], stats[0], (logits[0] if logits else None)

    @torch.no_grad()
    def generate_batch(self, seqs, cfg: LRUConfig,
                       max_new_tokens: int = 128, prefill_chunk: int = 512,
                       stop_ids: Optional[List[int]] = None,
                       forced_prefix: Optional[List[int]] = None,
                       choice_token_ids: Optional[List[int]] = None,
                       meter=None, on_step=None):
        """Greedy decoding of several sequences together.

        seqs: list of token-id tensors, (1, n) or (n,). Prompts are RIGHT-padded,
        so every row's real tokens start at column 0 and meet the prefill chunk
        boundaries exactly where they would alone: eviction (which runs after
        each chunk) then makes the same choices as an unbatched run. Each row's
        first output comes from its own last real token. Rows keep their own
        positions, budget and stop; a finished row leaves the batch.

        Returns (texts, stats, choice_logits). Each row's GenStats holds the
        BATCH's time and energy (the GPU works on all rows at once); callers
        decide how to share them. batch_size is set on every row.
        """
        meter = meter if (meter is not None and meter.enabled) else None
        rows = []
        for s in seqs:
            s = s.view(-1).to(self.device)
            if forced_prefix:
                s = torch.cat([s, torch.tensor(forced_prefix, device=self.device)])
            rows.append(s)
        B = len(rows)
        lens = [int(r.numel()) for r in rows]
        P = max(lens)
        ids, pos = self._right_pad(rows, [0] * B)
        last = torch.tensor([n - 1 for n in lens], device=self.device)   # column of each row's last token

        cache = self.new_cache(cfg)
        stats = [GenStats(prompt_tokens=n, batch_size=B) for n in lens]
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()

        # ---- prefill in chunks
        t0 = time.perf_counter()
        if meter:
            meter.start("prefill")
        logits = None
        self._phase = "prefill"
        self._qq = None
        with region("prefill"):
            if cfg.question_share > 0 and cfg.question_len and cache.tracks_use:
                self._record_question(rows, lens, cfg)
            for s in range(0, P, prefill_chunk):
                e = min(s + prefill_chunk, P)
                take = (last - s).clamp(0, e - s - 1)           # each row's last token, if in this chunk
                chunk_logits = self._forward(ids[:, s:e], s, cache,
                                             positions=pos[:, s:e], take=take)
                here = ((last >= s) & (last < e)).view(B, 1)
                logits = chunk_logits if logits is None else torch.where(here, chunk_logits, logits)
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        self._qq = self._qq_pos = None           # question scoring is for prefill only
        prefill_s = time.perf_counter() - t0
        e_prefill = meter.stop("prefill") if meter else None

        # ---- choice mode: no decoding, just pick the best option token
        if choice_token_ids:
            sub = logits[:, choice_token_ids]
            picks = sub.argmax(-1).tolist()
            texts = [self.tok.decode([choice_token_ids[p]]) for p in picks]
            choice = sub.tolist()
            row_info = [cache.row_stats(r, lens[r]) for r in range(B)]
            self._finish(stats, row_info, cache, prefill_s, 0.0, e_prefill, None, meter)
            return texts, stats, choice

        # ---- greedy decode; finished rows leave the batch
        t0 = time.perf_counter()
        if meter:
            meter.start("decode")
        stop_set = set(stop_ids or [])
        out_ids: List[List[int]] = [[] for _ in range(B)]
        active = list(range(B))                       # original row index per batch row
        next_pos = torch.tensor(lens, device=self.device)
        stopped = [False] * B
        row_info: List[Optional[dict]] = [None] * B
        self._phase = "decode"
        if on_step:                                    # profiler hook: prefill done
            on_step()
        if self._static_decode_ok(B, cfg):
            # one row on a fixed-size cache, replayed from a CUDA graph
            with region("decode"):
                out_ids[0], stopped[0], row_info[0], cache = self._decode_static(
                    cache, logits, lens[0], max_new_tokens, stop_set, on_step)
        else:
            with region("decode"):
                for step in range(max_new_tokens + 1):
                    nxt = logits.argmax(-1)
                    nxt_list = nxt.tolist()                # the one sync per step
                    keep = []
                    for j, r in enumerate(active):
                        t = nxt_list[j]
                        stopped[r] = t in stop_set
                        if stopped[r] or len(out_ids[r]) >= max_new_tokens:
                            # row finished: read its stats before it leaves the batch
                            row_info[r] = cache.row_stats(j, lens[r] + len(out_ids[r]))
                        else:
                            out_ids[r].append(t)
                            keep.append(j)
                    if not keep:
                        break
                    if len(keep) < len(active):
                        sel = torch.tensor(keep, device=self.device)
                        cache.select_rows(sel)
                        nxt, next_pos = nxt[sel], next_pos[sel]
                        active = [active[j] for j in keep]
                    logits = self._forward(nxt.view(-1, 1), 0, cache,
                                           positions=next_pos.view(-1, 1))
                    next_pos = next_pos + 1
                    if on_step:                            # profiler hook: one decode step done
                        on_step()
        self._phase = "prefill"
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        decode_s = time.perf_counter() - t0
        e_decode = meter.stop("decode") if meter else None

        for r in range(B):
            stats[r].new_tokens = len(out_ids[r])
            stats[r].hit_cap = not stopped[r] and len(out_ids[r]) >= max_new_tokens
        self._finish(stats, row_info, cache, prefill_s, decode_s, e_prefill, e_decode, meter)
        texts = [self.tok.decode(o, skip_special_tokens=True) for o in out_ids]
        return texts, stats, None

    def _finish(self, stats, row_info, cache: LRUCache, prefill_s, decode_s,
                e_prefill, e_decode, meter):
        peak_gpu = (torch.cuda.max_memory_allocated() / 2 ** 20
                    if self.device.type == "cuda" else None)
        per_token = (self.num_layers * self.Hkv * self.d * 2 *
                     next(self.model.parameters()).element_size())
        for st, info in zip(stats, row_info):
            info = info or {}
            st.prefill_s, st.decode_s = prefill_s, decode_s
            st.peak_kv_tokens = cache.peak_tokens
            # this row's share of the cache when it finished
            if st.batch_size > 1:
                st.final_kv_mb = cache.peak_tokens * per_token / 2 ** 20
            else:
                st.final_kv_mb = cache.kv_bytes() / 2 ** 20
            st.evict_s = cache.evict_s
            st.evicted = info.get("evicted", 0)
            st.mean_staleness = info.get("mean_staleness")
            st.never_used_share = info.get("never_used_share")
            st.kept_by_position = info.get("kept_by_position")
            st.peak_gpu_mb = peak_gpu
            if meter:
                st.energy_prefill_j, st.energy_decode_j = e_prefill, e_decode
                parts = [e_prefill, e_decode]
                st.energy_total_j = sum(p for p in parts if p is not None)
                seconds = prefill_s + decode_s
                st.gpu_idle_w = meter.idle_w
                if meter.idle_w is not None:
                    st.energy_dynamic_j = st.energy_total_j - meter.idle_w * seconds
                tokens = st.prompt_tokens + st.new_tokens
                if tokens and st.batch_size == 1:
                    st.energy_per_token_j = st.energy_total_j / tokens


class _DecodeStep:
    """One decode step on a static cache, fed through fixed input tensors.

    With graph=True the step is captured once as a CUDA graph and replayed;
    otherwise it simply runs (CPU tests).
    """

    def __init__(self, lm: LRULM, cache: LRUCache, graph: bool):
        self.lm, self.cache = lm, cache
        self.ids = torch.zeros((1, 1), dtype=torch.long, device=lm.device)
        self.pos = torch.zeros((1, 1), dtype=torch.long, device=lm.device)
        self.graph = None
        self.logits = None
        if graph:
            self._capture()

    def _state(self) -> List[torch.Tensor]:
        c = self.cache
        out = [c._evicted, c._stale, c._never, c._write]
        for st in c.layers:
            out += [st.k, st.v, st.pos, st.last_used]
        return out

    @torch.no_grad()
    def _capture(self):
        # warm-up runs on a side stream (CUDA graph rule) change the cache, so
        # save its state first and put it back before capturing
        saved = [t.clone() for t in self._state()]
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(2):
                self.lm._forward(self.ids, 0, self.cache, positions=self.pos)
        torch.cuda.current_stream().wait_stream(side)
        for t, v in zip(self._state(), saved):
            t.copy_(v)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.logits = self.lm._forward(self.ids, 0, self.cache, positions=self.pos)

    def run(self) -> torch.Tensor:
        if self.graph is None:
            return self.lm._forward(self.ids, 0, self.cache, positions=self.pos)
        self.graph.replay()
        return self.logits
