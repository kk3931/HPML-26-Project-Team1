"""
A small, explicit decoder forward pass for Llama-style HF models (Llama 2/3, Qwen2/2.5,
Qwen3, Mistral) that routes attention through ScissorhandsCache.

Why a hand-written loop instead of model.generate():
  * HF's Cache/mask internals change between releases; this only depends on the
    module layout (embed_tokens, layers[i].{input_layernorm, self_attn, post_attention_layernorm,
    mlp}, norm, rotary_emb, lm_head), which has been stable for years.
  * It lets us do chunked prefill: the prompt is streamed in chunks, and the cache is
    compressed whenever it exceeds the budget, so peak KV memory stays ~B + chunk even
    for 100k-token LongBench v2 contexts (Algorithm 1 treats prompt + generation as one stream).
  * Only the last position goes through lm_head (full-prompt logits would be ~19 GB at 32k).

cuda_graph=True: decode steps run _decode_static, a forward with no host reads or host state, on
the cache's static buffers (cache.py, make_static), and on a GPU it is captured once into a CUDA
graph and replayed (_GraphedDecode). A decode step of a small model launches hundreds of kernels
and the GPU waits on Python between them; a replay launches them all at once. Prefill stays eager.
The step attends over the layer's whole buffer with the unused slots masked, so its logits can
differ from the eager loop's in the last bits (a reduction over more, zero-weight, terms).

The loop also makes no per-step GPU->CPU sync, as VaSE's impl nosync (_decode_nosync): the step
picks the next token on the GPU and feeds it to the next step itself, and the host reads the
tokens back every CHECK_EVERY steps to look for a stop token. Steps run past a stop token are
undone (cache.rollback); a check also runs before any step that would evict, so those steps
never evict and undoing them is exact, and before any step past a sliding window, which the eager
loop only reaches when no stop token came first. Their time and energy stay in the measurement
(at most CHECK_EVERY steps per answer: a stop token produced right after a check is read back
CHECK_EVERY steps later), as in VaSE.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import List, Optional

import torch
import torch.nn.functional as F

from .cache import ScissorhandsCache, ScissorhandsConfig

CHECK_EVERY = 16  # cuda_graph: decode steps between reads of the generated tokens (VaSE's nosync value)


def _rotate_half(x):
    x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2:]
    return torch.cat((-x2, x1), dim=-1)


def _apply_rope(q, k, cos, sin):
    cos, sin = cos.unsqueeze(1), sin.unsqueeze(1)  # (b,1,L,d)
    return (q * cos) + (_rotate_half(q) * sin), (k * cos) + (_rotate_half(k) * sin)


@dataclass
class GenStats:
    prompt_tokens: int = 0
    new_tokens: int = 0
    prefill_s: float = 0.0
    decode_s: float = 0.0
    peak_kv_tokens_per_head: int = 0
    final_kv_tokens_per_head: int = 0            # left after the last pass's compression; NOT what the answer saw
    # Tokens per head the last forward pass attended over. In choice mode that pass produces the answer,
    # so this is the cache the answer was read from: the cache before the last chunk plus that chunk.
    answer_kv_tokens_per_head: int = 0
    final_kv_mb: float = 0.0
    full_kv_mb: float = 0.0
    compressions: int = 0
    peak_gpu_mb: float = 0.0
    peak_cache_mb: float = 0.0                   # most memory held at once: KV + stored queries, all layers
    q_hist_mb: float = 0.0                       # stored queries at the end (not in final_kv_mb)
    compress_s: float = 0.0                      # part of prefill_s + decode_s spent in Algorithm 2
    evict_tie_share: Optional[float] = None      # share of evicted tokens that tied with the worst kept
    kept_by_position: Optional[List[float]] = None  # share of tokens kept per tenth of the sequence
    # Share of (layer, KV head) pairs whose answer pass attended over every `watch_positions` token
    # (e.g. a planted needle's answer code); None if no positions were given.
    needle_seen: Optional[float] = None
    # The same for the pass that produced the last token (generate mode: after decoding, under the
    # evictions decoding made); equal to needle_seen in choice mode, where nothing is decoded.
    needle_seen_end: Optional[float] = None
    choice_logits: Optional[List[float]] = None  # A/B/C/D logits in choice mode
    graph_captures: Optional[int] = None         # CUDA graphs captured while decoding (cuda_graph on a GPU)
    # Zeus energy (Joules); None when energy measurement is off/unavailable
    energy_prefill_j: Optional[float] = None
    energy_decode_j: Optional[float] = None
    energy_total_j: Optional[float] = None       # GPU energy for the whole answer
    energy_dynamic_j: Optional[float] = None     # total minus idle_W * seconds
    energy_per_token_j: Optional[float] = None   # total / (prompt + generated tokens)
    energy_cpu_j: Optional[float] = None
    energy_dram_j: Optional[float] = None
    gpu_idle_w: Optional[float] = None


class _DecodeState:
    """The decode loop's state on the device, which _decode_step advances by itself: the token to
    feed, its position, its index, and every generated token (tokens[0] from prefill)."""

    def __init__(self, first: torch.Tensor, pos: int, max_new_tokens: int, device):
        self.ids = first.view(1, 1).clone()
        self.pos = torch.tensor([pos], device=device)
        self.step = torch.zeros(1, dtype=torch.long, device=device)
        self.tokens = torch.zeros(max_new_tokens + 1, dtype=torch.long, device=device)
        self.tokens[0] = first.view(())


def _capture_error(exc: BaseException) -> BaseException:
    """What to raise for an error from a CUDA graph capture. torch.cuda.graph ends the capture on its
    way out even after an error, and ending a broken capture can raise a CUDA error in place of the
    out-of-memory error that broke it; the eval scripts catch OutOfMemoryError to record the answer
    as OOM and go on, so an out-of-memory error anywhere in the chain is raised as one."""
    seen, e = set(), exc
    while e is not None and id(e) not in seen:
        seen.add(id(e))
        if isinstance(e, torch.cuda.OutOfMemoryError) or "out of memory" in str(e).lower():
            # a new error, not e itself: e is in exc's chain, and raising it from exc would make a cycle
            return exc if e is exc and isinstance(exc, torch.cuda.OutOfMemoryError) \
                else torch.cuda.OutOfMemoryError(str(e))
        e = e.__cause__ or e.__context__
    return exc


class _GraphedDecode:
    """Replays _decode_step from a CUDA graph. The first step runs eagerly (warmup: kernel
    selection, cuBLAS workspaces), the next one is captured (capture records kernels without
    running them, so it is replayed at once). invalidate() after the cache's buffers move (a full
    cache growing): the graph holds their addresses. Eviction rewrites the buffers in place, and
    every position and counter the step reads lives on the GPU, so the graph stays valid across it."""

    def __init__(self, lm: "ScissorhandsLM", cache: ScissorhandsCache, state: _DecodeState):
        self.lm, self.cache, self.state = lm, cache, state
        self.stream = torch.cuda.Stream()  # graphs are captured on a side stream
        self.graph = None
        self.warm = False
        self.captures = 0

    def invalidate(self):
        self.graph = None

    def __call__(self):
        cur = torch.cuda.current_stream()
        self.stream.wait_stream(cur)
        with torch.cuda.stream(self.stream):
            if not self.warm:
                self.lm._decode_step(self.cache, self.state)
                self.warm = True
            else:
                if self.graph is None:
                    graph = torch.cuda.CUDAGraph()
                    try:
                        with torch.cuda.graph(graph, stream=self.stream):
                            self.lm._decode_step(self.cache, self.state)
                    except Exception as e:  # capture records kernels without running them: no state changed
                        err = _capture_error(e)
                        if err is e:
                            raise
                        raise err from e
                    self.graph = graph
                    self.captures += 1
                self.graph.replay()
        cur.wait_stream(self.stream)


class ScissorhandsLM:
    def __init__(self, model, tokenizer, fp32_attention: bool = False, cuda_graph: bool = False):
        self.model = model
        # Decode with _decode_static, replayed from a CUDA graph on a GPU (eagerly on a CPU, for tests).
        self.cuda_graph = cuda_graph
        self._replay = True  # tests: False runs the static step eagerly on a GPU too
        self.check_every = CHECK_EVERY
        self.fp32_attention = fp32_attention  # prefill softmax in fp32; decode and scoring always use it
        self.tok = tokenizer
        cfg = model.config
        self.base = model.model
        self.num_layers = cfg.num_hidden_layers
        self.H = cfg.num_attention_heads
        self.Hkv = getattr(cfg, "num_key_value_heads", None) or self.H
        self.d = getattr(cfg, "head_dim", None) or cfg.hidden_size // self.H
        self.device = next(model.parameters()).device
        self.dtype = next(p for p in model.parameters() if p.is_floating_point()).dtype
        if getattr(cfg, "use_sliding_window", False):
            raise ValueError("sliding-window attention models are not supported")
        # Qwen2/3 carry a `sliding_window` they only use with use_sliding_window=True. Mistral has no such
        # switch: a set `sliding_window` (4096 in v0.1) is always on, and this loop attends over the whole
        # cache, so refuse any pass that would reach past the window.
        self.sliding_window = None if hasattr(cfg, "use_sliding_window") else getattr(cfg, "sliding_window", None)

    # ------------------------------------------------------------------ core
    @torch.no_grad()
    def _attend(self, q, k_all, v_all, L):
        """q: (b,H,L,d); k_all/v_all: (b,Hkv,n,d) whose last L entries are this chunk."""
        b, H, _, d = q.shape
        n = k_all.shape[2]
        g = H // self.Hkv
        if L == 1:
            # decode: one query, everything in the cache is in the past
            qg = q.view(b, self.Hkv, g, 1, d).float()
            att = torch.einsum("bhgqd,bhnd->bhgqn", qg, k_all.float()) * (d ** -0.5)
            att = torch.softmax(att, dim=-1)
            out = torch.einsum("bhgqn,bhnd->bhgqd", att, v_all.float())
            return out.reshape(b, H, 1, d).to(q.dtype)
        # prefill chunk: cached part fully visible, chunk part causal
        mask = torch.ones(L, n, dtype=torch.bool, device=q.device)
        mask[:, n - L:] = torch.tril(mask[:, n - L:])
        k_rep = k_all.repeat_interleave(g, dim=1) if g > 1 else k_all
        v_rep = v_all.repeat_interleave(g, dim=1) if g > 1 else v_all
        if self.fp32_attention:
            out = F.scaled_dot_product_attention(q.float(), k_rep.float(), v_rep.float(), attn_mask=mask)
            return out.to(q.dtype)
        return F.scaled_dot_product_attention(q, k_rep, v_rep, attn_mask=mask)

    def _check_window(self, start_pos, L):
        if self.sliding_window is not None and start_pos + L > self.sliding_window:
            raise ValueError(f"position {start_pos + L - 1} is past this model's {self.sliding_window}-token "
                             "sliding window, which isn't supported")

    def _qkv(self, layer, x, cos, sin):
        """Post-RoPE q (b,H,L,d), k and v (b,Hkv,L,d) of one layer."""
        b, L = x.shape[:2]
        attn = layer.self_attn
        h = layer.input_layernorm(x)
        q = attn.q_proj(h).view(b, L, self.H, self.d)
        k = attn.k_proj(h).view(b, L, self.Hkv, self.d)
        v = attn.v_proj(h).view(b, L, self.Hkv, self.d).transpose(1, 2)
        if hasattr(attn, "q_norm"):  # Qwen3
            q, k = attn.q_norm(q), attn.k_norm(k)
        q, k = q.transpose(1, 2), k.transpose(1, 2)
        q, k = _apply_rope(q, k, cos, sin)
        return q, k, v

    @torch.no_grad()
    def _decode_static(self, input_ids, pos, cache: ScissorhandsCache):
        """One decode token (input_ids (1,1), pos (1,), both on the device) on the cache's static
        buffers, with no host reads or host state, so a CUDA graph can replay it. The caller runs
        cache.grow_static() before and cache.after_static_step() after. Returns (1, V) logits."""
        b = input_ids.shape[0]
        x = self.base.embed_tokens(input_ids)
        cos, sin = self.base.rotary_emb(x, pos.unsqueeze(0))
        g = self.H // self.Hkv
        for i, layer in enumerate(self.base.layers):
            q, k, v = self._qkv(layer, x, cos, sin)
            k_all, v_all, valid = cache.append_static(i, k, v, q, pos)
            # _attend's decode branch over the whole buffer, the slots past n masked out
            qg = q.view(b, self.Hkv, g, 1, self.d).float()
            att = torch.einsum("bhgqd,bhnd->bhgqn", qg, k_all.float()) * (self.d ** -0.5)
            att = torch.softmax(att.masked_fill(~valid, float("-inf")), dim=-1)
            out = torch.einsum("bhgqn,bhnd->bhgqd", att, v_all.float()).reshape(b, self.H, 1, self.d).to(q.dtype)
            x = x + layer.self_attn.o_proj(out.transpose(1, 2).reshape(b, 1, self.H * self.d))
            x = x + layer.mlp(layer.post_attention_layernorm(x))
        x = self.base.norm(x)
        return self.model.lm_head(x).float()[:, -1]

    @torch.no_grad()
    def _decode_step(self, cache: ScissorhandsCache, s: _DecodeState):
        """Feed s.ids, pick the next token (greedy) and set it up as the next input, all on the device."""
        logits = self._decode_static(s.ids, s.pos, cache)
        nxt = torch.argmax(logits, dim=-1)                      # (1,)
        s.step.add_(1)
        s.tokens.index_copy_(0, s.step, nxt)
        s.ids.copy_(nxt.view(1, 1))
        s.pos.add_(1)

    @torch.no_grad()
    def _decode_nosync(self, logits, T, max_new_tokens, stop, cache: ScissorhandsCache, stats: GenStats):
        """Greedy decoding on the static cache with no per-step sync (module docstring). Returns the
        generated tokens, the same as the eager loop's."""
        cache.make_static()
        s = _DecodeState(torch.argmax(logits[0]), T, max_new_tokens, self.device)
        graphed = _GraphedDecode(self, cache, s) if self.device.type == "cuda" and self._replay else None
        fed = 0         # tokens fed so far: tokens[:fed]
        checked = 0     # tokens[:checked] are known not to be stop tokens
        snaps = {}      # step -> cache.snapshot() before it, since the last check
        cut = None      # index of the first stop token, once found

        def first_stop(lo, hi):
            for j, t in enumerate(s.tokens[lo:hi].tolist()):  # the sync
                if t in stop:
                    return lo + j
            return None

        window = self.sliding_window
        while fed < max_new_tokens:
            # Read the tokens back every check_every steps, and before any step that evicts (steps run past
            # a stop token are undone, which is only exact if they didn't evict) or that crosses a sliding
            # window (the eager loop never feeds a token past its stop token, so it only raises there when
            # no stop token came first).
            if (fed - checked >= self.check_every or cache.would_compress()
                    or (window is not None and T + fed + 1 > window)):
                cut = first_stop(checked, fed + 1)   # through the token about to be fed
                if cut is not None:
                    break
                checked = fed + 1
                snaps.clear()
            self._check_window(T + fed, 1)
            snaps[fed] = cache.snapshot()
            if cache.grow_static() and graphed is not None:
                graphed.invalidate()
            if graphed is not None:
                graphed()
            else:
                self._decode_step(cache, s)
            cache.after_static_step(T + fed)
            fed += 1
        if cut is None:
            cut = first_stop(checked, fed)
        if cut is not None and cut < fed:
            cache.rollback(fed - cut, snaps[cut])  # steps cut.. fed a stop token or what followed it
            fed = cut
        if graphed is not None:
            stats.graph_captures = graphed.captures
        return s.tokens[:fed].tolist()

    @torch.no_grad()
    def _forward(self, input_ids, start_pos, cache: ScissorhandsCache):
        """Run tokens [start_pos, start_pos+L) through the model; returns last-position logits."""
        b, L = input_ids.shape
        self._check_window(start_pos, L)
        positions =torch.arange(start_pos, start_pos + L, device=self.device)
        x = self.base.embed_tokens(input_ids)
        cos, sin = self.base.rotary_emb(x, positions.unsqueeze(0))
        for i, layer in enumerate(self.base.layers):
            attn = layer.self_attn
            q, k, v = self._qkv(layer, x, cos, sin)
            k_all, v_all = cache.append(i, k, v, positions)
            out = self._attend(q, k_all, v_all, L)
            cache.record_queries(i, q, positions)
            cache.maybe_compress(i, current_pos=start_pos + L - 1)
            x = x + attn.o_proj(out.transpose(1, 2).reshape(b, L, self.H * self.d))
            x = x + layer.mlp(layer.post_attention_layernorm(x))
        x = self.base.norm(x[:, -1:])
        return self.model.lm_head(x).float()[:, -1]

    def new_cache(self, sh_cfg: ScissorhandsConfig) -> ScissorhandsCache:
        return ScissorhandsCache(self.num_layers, self.H, self.Hkv, self.d, sh_cfg)

    # ------------------------------------------------------------------ public API
    @torch.no_grad()
    def generate(self, input_ids: torch.Tensor, sh_cfg: ScissorhandsConfig,
                 max_new_tokens: int = 128, prefill_chunk: int = 512,
                 stop_ids: Optional[List[int]] = None, forced_prefix: Optional[List[int]] = None,
                 choice_token_ids: Optional[List[int]] = None, meter=None,
                 watch_positions: Optional[List[int]] = None):
        """Greedy decoding. If choice_token_ids is given, returns the argmax over those
        ids at the first step after the (optional) forced prefix instead of generating.
        `meter` (scissorhands.energy.EnergyMeter) records Zeus energy for prefill, decode
        and the whole answer."""
        meter = meter if (meter is not None and meter.enabled) else None
        input_ids = input_ids.to(self.device)
        if forced_prefix:
            input_ids = torch.cat([input_ids, torch.tensor([forced_prefix], device=self.device)], 1)
        cache = self.new_cache(sh_cfg)
        stats = GenStats(prompt_tokens=input_ids.shape[1])
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()

        if meter:
            meter.begin("answer")
            meter.begin("prefill")
        t0 = time.perf_counter()
        T = input_ids.shape[1]
        logits = None
        for s in range(0, T, prefill_chunk):
            logits = self._forward(input_ids[:, s:s + prefill_chunk], s, cache)
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        stats.prefill_s = time.perf_counter() - t0
        if watch_positions:
            stats.needle_seen = cache.seen_share(watch_positions)
        e_pre = meter.end("prefill") if meter else {}
        # In choice mode nothing is decoded, so a decode window would only read counter noise.
        measure_decode = meter is not None and choice_token_ids is None
        if measure_decode:
            meter.begin("decode")

        out_ids: List[int] = []
        choice = None
        t1 = time.perf_counter()
        if choice_token_ids is not None:
            sub = logits[0, choice_token_ids]
            choice = int(torch.argmax(sub))
            stats.choice_logits = sub.tolist()
        else:
            stop = set(stop_ids or [])
            pos = T
            if self.cuda_graph and max_new_tokens > 0:
                out_ids = self._decode_nosync(logits, T, max_new_tokens, stop, cache, stats)
            for _ in range(0 if self.cuda_graph else max_new_tokens):
                nxt = int(torch.argmax(logits[0]))
                if nxt in stop:
                    break
                out_ids.append(nxt)
                logits = self._forward(torch.tensor([[nxt]], device=self.device), pos, cache)
                pos += 1
        if self.device.type == "cuda":
            torch.cuda.synchronize()
            stats.peak_gpu_mb = torch.cuda.max_memory_allocated() / 2**20
        stats.decode_s = time.perf_counter() - t1
        if meter:
            if measure_decode:
                stats.energy_decode_j = meter.end("decode")["gpu_j"]
            e_all = meter.end("answer")
            stats.energy_prefill_j = e_pre["gpu_j"]
            stats.energy_total_j = e_all["gpu_j"]
            stats.energy_per_token_j = e_all["gpu_j"] / (T + len(out_ids))
            stats.energy_cpu_j = e_all.get("cpu_j")
            stats.energy_dram_j = e_all.get("dram_j")
            if meter.idle_w is not None:
                stats.gpu_idle_w = meter.idle_w
                stats.energy_dynamic_j = e_all["gpu_j"] - meter.idle_w * e_all["s"]
        stats.new_tokens = len(out_ids)
        stats.peak_kv_tokens_per_head = cache.peak_tokens
        stats.final_kv_tokens_per_head = max(cache.kv_tokens())
        stats.answer_kv_tokens_per_head = cache.attended_tokens
        stats.final_kv_mb = cache.kv_bytes() / 2**20
        total = T + len(out_ids)
        elt = torch.finfo(self.dtype).bits // 8
        stats.full_kv_mb = 2 * self.num_layers * self.Hkv * self.d * total * elt / 2**20
        stats.compressions = cache.compressions()
        stats.peak_cache_mb = cache.peak_bytes / 2**20
        stats.q_hist_mb = cache.q_bytes() / 2**20
        stats.compress_s = cache.compress_s
        stats.evict_tie_share = cache.tie_share()
        stats.kept_by_position = cache.kept_by_position(total)
        if watch_positions:
            stats.needle_seen_end = cache.seen_share(watch_positions)
        return out_ids, choice, stats
