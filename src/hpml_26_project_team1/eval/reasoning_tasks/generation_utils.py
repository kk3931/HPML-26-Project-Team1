from typing import Optional, List
import torch
from transformers import DynamicCache
from modified.transformers.cache_utils import EvictCache
from cuda_graph import GraphedDecode

from transformers.generation.logits_process import TopPLogitsWarper
import time
def batch_exist_generate(
    model,
    input_ids: torch.LongTensor,
    attention_mask: Optional[torch.LongTensor] = None,
    max_length: int = 100,
    do_sample: bool = False,
    verbose: bool = False,
    monitor=None,
    energy_out: Optional[dict] = None,
    check_every: int = 1,
    host_cache_len: bool = False,
    ignore_eos: bool = False,
    cuda_graph: bool = False,
    step_hook=None,
    **model_kwargs,
):
    """
    Modified generation loop that dynamically adjusts batch size by filtering finished sequences
    and reorganizing the KV cache.

    check_every / host_cache_len / cuda_graph: impl switches (impls.py); the defaults are VaSE's loop.
    step_hook(step, rows): called at the start of every step, inside its profiler span (profiling/
    marks steps with it; a model forward hook would not run when a CUDA graph is replayed).
    ignore_eos: never mark rollouts finished (profiling only: every impl then does identical
    work, all rows for all steps; the finished-rollout check still runs and costs the same).

    If `monitor` (an energy_utils.EnergyMonitor) is given, `energy_out` is filled with:
      prefill:        energy of step 0 (forward over the full prompt + sampling the first token)
      decode:         energy of steps 1..N (one token per active row; eviction happens here)
      prefill_tokens: tokens processed in prefill (rows x prompt length)
      decode_tokens:  tokens processed in decode (sum of active rows over decode steps)
    """
    if monitor:
        assert energy_out is not None, "pass energy_out={} to receive the measurements"
    # Initialize variables
    if model_kwargs.get('cache_implementation', None) == 'evict':
        cache_config = model_kwargs['cache_config'].copy()
        current_cache = EvictCache(config=model.config, host_cache_len=host_cache_len,
                                   device_q_pos=cuda_graph, **cache_config)
    else:
        assert not cuda_graph, "cuda_graph needs cache_implementation='evict'"
        current_cache = DynamicCache()
    decoder = GraphedDecode(model, current_cache) if cuda_graph else None
    if verbose: print("KV Cache:", current_cache)

    generation_config, model_kwargs = model._prepare_generation_config(None)
    generated = input_ids

    if isinstance(generation_config.eos_token_id, list):
        eos_token_id = generation_config.eos_token_id[0]
        eos_token_ids = torch.tensor(generation_config.eos_token_id, device=input_ids.device)
    else:
        eos_token_id = generation_config.eos_token_id
    initial_batch_size = input_ids.shape[0]

    device = input_ids.device
    finished = torch.zeros(initial_batch_size, dtype=torch.bool, device=device)
    
    cur_input = generated
    cur_to_orig = torch.arange(initial_batch_size, device=device)

    if do_sample:
        top_p_warper = TopPLogitsWarper(top_p=generation_config.top_p, min_tokens_to_keep=1)

    if monitor:
        phase = "prefill"
        decode_tokens = 0
        monitor.begin("prefill")

    for step in range(max_length - generated.shape[1]):
        # Named spans for the profiler (profiling/); negligible cost when it is not running.
        with torch.profiler.record_function("prefill" if step == 0 else "decode_step"):
            if step_hook:
                step_hook(step, cur_input.shape[0])
            if monitor and step > 0:
                decode_tokens += cur_input.shape[0]  # one token per active row (shape only, no sync (~finished).sum().item())

            # Forward pass: get next token logits and updated past_key_values
            with torch.no_grad(), torch.profiler.record_function("forward"):
                if decoder:
                    step_logits = decoder(cur_input, attention_mask)
                else:
                    outputs = model(
                        cur_input,
                        attention_mask=attention_mask,
                        past_key_values=current_cache,
                        use_cache=True,
                        logits_to_keep=1,
                    )
                    current_cache = outputs.past_key_values
                    step_logits = outputs.logits

            with torch.profiler.record_function("sample"):
                logits = step_logits[:, -1, :].clone().float()
                logits = logits.to(input_ids.device)

                if do_sample:
                    logits /= generation_config.temperature
                    processed_logits = top_p_warper(cur_input, logits)
                    probs = torch.softmax(processed_logits, dim=-1)
                    next_tokens = torch.multinomial(probs, num_samples=1)
                else:
                    next_tokens = torch.argmax(logits, dim=-1, keepdim=True)

                if check_every > 1:
                    # Rollouts that finished since the last check stay in the batch until the
                    # next one; keep feeding them EOS so their output is unchanged.
                    next_tokens = torch.where(finished[cur_to_orig].unsqueeze(1), eos_token_id, next_tokens)

            # Prefill ends once the first token is sampled; everything after is decode.
            if monitor and step == 0:
                energy_out["prefill"] = monitor.end("prefill")
                phase = "decode"
                monitor.begin("decode")

            new_tokens_full = torch.full((initial_batch_size, 1), eos_token_id,
                                         dtype=next_tokens.dtype, device=device)
            new_tokens_full[cur_to_orig] = next_tokens

            # Append the token to each sequence.
            generated = torch.cat([generated, new_tokens_full], dim=1)
            if attention_mask is not None:
                attention_mask = torch.cat([attention_mask, torch.ones((attention_mask.size(0), 1), device=device)], dim=1)


            # Update finished flags for the active sequences.
            if ignore_eos:
                pass
            elif isinstance(generation_config.eos_token_id, list):
                finished[cur_to_orig] |= torch.isin(next_tokens.squeeze(1), eos_token_ids)
            else:
                finished[cur_to_orig] |= (next_tokens.squeeze(1) == eos_token_id)

            # Checking for finished rollouts reads GPU state on the host (a synchronization);
            # baseline does it every step (check_every=1).
            if (step + 1) % check_every == 0:
                with torch.profiler.record_function("batch_shrink"):
                    # If all sequences are finished, break.
                    if finished.all():
                        break

                    # Determine which sequences in the current batch (cache) are still active.
                    current_finished = finished[cur_to_orig]
                    active_local = ~current_finished
                    if active_local.sum().item() < cur_to_orig.shape[0]:
                        active_indices_local = torch.nonzero(active_local, as_tuple=False).squeeze(-1)
                        # Update the kv cache using indices relative to the current cache.
                        print("active batch index", active_indices_local, "len:", generated.size(-1), flush=True)
                        current_cache.batch_select_indices(active_indices_local)

                        if attention_mask is not None:
                            attention_mask = attention_mask[active_indices_local]

                        cur_to_orig = cur_to_orig[active_indices_local]

            # Prepare the next input tokens using the updated mapping.
            cur_input = generated[cur_to_orig, -1:].clone()

    if monitor:
        energy_out[phase] = monitor.end(phase)  # closes decode (or prefill if the loop never ran)
        energy_out.setdefault("decode", {"time_s": 0.0, "gpu_energy_j": 0.0})
        energy_out["prefill_tokens"] = input_ids.shape[0] * input_ids.shape[1]
        energy_out["decode_tokens"] = decode_tokens

    return generated
