from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass, field

import torch
from transformers.cache_utils import DynamicCache


def _record_region(enabled: bool, label: str):
    return torch.profiler.record_function(label) if enabled else nullcontext()


@dataclass
class H2OState:
    heavy_hitter_size: int
    recent_size: int
    enabled: bool = True
    profile: bool = False
    scores: list[torch.Tensor | None] = field(default_factory=list)
    positions: list[torch.Tensor | None] = field(default_factory=list)
    evicted_kv_entries: int = 0
    peak_cache_tokens: int = 0

    @property
    def budget(self) -> int:
        return self.heavy_hitter_size + self.recent_size

    def update_layer(
        self,
        cache: DynamicCache,
        layer_idx: int,
        attention: torch.Tensor | None,
        new_positions: torch.Tensor,
    ) -> None:
        batch_size = new_positions.shape[0]
        query_length = new_positions.shape[1]
        layer_count = len(cache.layers)
        self._ensure_layers(layer_count)

        layer = cache.layers[layer_idx]
        keys = layer.keys
        values = layer.values
        key_length = keys.shape[2]
        past_length = key_length - query_length
        kv_heads = keys.shape[1]
        self.peak_cache_tokens = max(self.peak_cache_tokens, key_length)

        if self.enabled:
            if attention is None:
                raise RuntimeError("the eager Qwen3 attention path did not return attention probabilities")
            with _record_region(self.profile, "h2o_score_update"):
                attention = attention.float()
                query_heads = attention.shape[1]
                if query_heads % kv_heads:
                    raise ValueError(
                        f"query heads ({query_heads}) must be divisible by KV heads ({kv_heads})"
                    )
                groups = query_heads // kv_heads
                new_scores = attention.reshape(
                    batch_size, kv_heads, groups, query_length, key_length
                ).sum(dim=2).sum(dim=2)

                scores = new_scores.new_zeros((batch_size, kv_heads, key_length))
                if past_length:
                    previous_scores = self.scores[layer_idx]
                    if previous_scores is None or previous_scores.shape[-1] != past_length:
                        raise RuntimeError("H2O score state does not match the retained KV cache")
                    scores[:, :, :past_length] = previous_scores
                scores += new_scores
        else:
            scores = None

        previous_positions = self.positions[layer_idx]
        if past_length:
            if previous_positions is None or previous_positions.shape[-1] != past_length:
                raise RuntimeError("position state does not match the retained KV cache")
            positions = torch.cat(
                (
                    previous_positions,
                    new_positions[:, None, :].expand(batch_size, kv_heads, query_length),
                ),
                dim=-1,
            )
        else:
            positions = new_positions[:, None, :].expand(
                batch_size, kv_heads, query_length
            ).clone()

        if self.enabled and key_length > self.budget:
            if self.recent_size <= 0 or self.heavy_hitter_size <= 0:
                raise ValueError("H2O heavy-hitter and recent budgets must both be positive")
            candidate_length = key_length - self.recent_size
            with _record_region(self.profile, "h2o_topk"):
                heavy = scores[:, :, :candidate_length].topk(
                    self.heavy_hitter_size, dim=-1
                ).indices.sort(dim=-1).values
            recent = torch.arange(
                candidate_length, key_length, device=keys.device
            ).view(1, 1, self.recent_size).expand(batch_size, kv_heads, -1)
            keep = torch.cat((heavy, recent), dim=-1)
            gather_index = keep.unsqueeze(-1).expand(-1, -1, -1, keys.shape[-1])
            with _record_region(self.profile, "h2o_kv_compaction"):
                self.evicted_kv_entries += (key_length - self.budget) * batch_size * kv_heads
                keys = keys.gather(2, gather_index).contiguous()
                values = values.gather(2, gather_index).contiguous()
                positions = positions.gather(2, keep).contiguous()
                scores = scores.gather(2, keep).contiguous()
                layer.keys = keys
                layer.values = values

        self.positions[layer_idx] = positions
        self.scores[layer_idx] = scores

    def _ensure_layers(self, layer_count: int) -> None:
        if not self.scores:
            self.scores = [None] * layer_count
            self.positions = [None] * layer_count
        elif len(self.scores) != layer_count:
            raise RuntimeError("cache layer count changed during generation")


class AttentionCapture:
    def __init__(self, cache: DynamicCache, state: H2OState):
        self.cache = cache
        self.state = state
        self.positions: torch.Tensor | None = None

    def hook(self, module, _inputs, output):
        if self.positions is not None:
            self.state.update_layer(
                self.cache,
                module.layer_idx,
                output[1],
                self.positions,
            )
        return output


@dataclass
class GenerationResult:
    token_ids: torch.Tensor
    cache: DynamicCache
    state: H2OState


def _causal_mask(
    batch_size: int,
    query_length: int,
    past_length: int,
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    key_length = past_length + query_length
    mask = torch.zeros((query_length, key_length), dtype=dtype, device=device)
    if query_length > 1:
        future = torch.triu(
            torch.ones((query_length, query_length), dtype=torch.bool, device=device),
            diagonal=1,
        )
        mask[:, past_length:].masked_fill_(future, torch.finfo(dtype).min)
    return mask.view(1, 1, query_length, key_length).expand(batch_size, 1, -1, -1)


def generate_greedy(
    model,
    input_ids: torch.Tensor,
    *,
    mode: str,
    max_new_tokens: int,
    heavy_hitter_size: int,
    recent_size: int,
    prefill_chunk_size: int = 64,
    eos_token_id: int | None = None,
    phase_context=None,
    profile: bool = False,
) -> GenerationResult:
    if mode not in {"full", "h2o"}:
        raise ValueError("mode must be 'full' or 'h2o'")
    if input_ids.ndim != 2 or input_ids.shape[0] != 1:
        raise ValueError("the LongBench runner currently expects one unpadded sample")
    if max_new_tokens < 1 or prefill_chunk_size < 1:
        raise ValueError("generation length and prefill chunk size must be positive")

    cache = DynamicCache(config=model.config)
    state = H2OState(
        heavy_hitter_size=heavy_hitter_size,
        recent_size=recent_size,
        enabled=mode == "h2o",
        profile=profile,
    )
    device = input_ids.device
    dtype = next(model.parameters()).dtype
    next_logits = None
    capture = AttentionCapture(cache, state)
    handles = [
        layer.self_attn.register_forward_hook(capture.hook)
        for layer in model.model.layers
    ]

    phase_context = phase_context or (lambda _name: nullcontext())
    try:
        with _record_region(profile, "prefill"):
            with phase_context("prefill"):
                for start in range(0, input_ids.shape[1], prefill_chunk_size):
                    end = min(start + prefill_chunk_size, input_ids.shape[1])
                    chunk_ids = input_ids[:, start:end]
                    positions = torch.arange(start, end, device=device).unsqueeze(0)
                    past_length = cache.get_seq_length()
                    capture.positions = positions
                    output = model(
                        input_ids=chunk_ids,
                        position_ids=positions,
                        attention_mask=_causal_mask(1, end - start, past_length, dtype, device),
                        past_key_values=cache,
                        use_cache=True,
                        output_attentions=False,
                        return_dict=True,
                    )
                    capture.positions = None
                    next_logits = output.logits[:, -1, :]

        with _record_region(profile, "decode"):
            with phase_context("decode"):
                generated = []
                for generated_index in range(max_new_tokens):
                    next_token = next_logits.argmax(dim=-1, keepdim=True)
                    generated.append(next_token)
                    if eos_token_id is not None and bool((next_token == eos_token_id).all()):
                        break
                    if generated_index + 1 == max_new_tokens:
                        break

                    position = input_ids.shape[1] + generated_index
                    positions = torch.tensor([[position]], device=device)
                    past_length = cache.get_seq_length()
                    capture.positions = positions
                    output = model(
                        input_ids=next_token,
                        position_ids=positions,
                        attention_mask=_causal_mask(1, 1, past_length, dtype, device),
                        past_key_values=cache,
                        use_cache=True,
                        output_attentions=False,
                        return_dict=True,
                    )
                    capture.positions = None
                    next_logits = output.logits[:, -1, :]
    finally:
        capture.positions = None
        for handle in handles:
            handle.remove()

    return GenerationResult(
        token_ids=torch.cat(generated, dim=1),
        cache=cache,
        state=state,
    )