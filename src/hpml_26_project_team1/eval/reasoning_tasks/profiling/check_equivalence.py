#!/usr/bin/env python3
"""Check that an impl (impls.py) computes the same thing as baseline, on fixed questions.

Two checks per (task, mode, budget, question), written to
profiling/{impl}/{task}_{config}/equivalence.json (next to that config's profile):

1. Teacher-forced: generate a reference sequence with baseline (fixed seed), then feed the same
   tokens through baseline and through the impl (no sampling, no batch shrinking) and compare the
   logits at every step. Eviction's own randomness is seeded identically, so an impl that only
   changes how the loop is driven should match exactly; numerical changes show up as a nonzero
   logit difference and, if large enough, as different top-1 tokens.
2. Sampled: generate with the same seed under both. Tokens agree until the first rollout
   finishes; after that the loops shrink the batch at different steps, so random draws differ
   (a statistical, not a numerical, difference).

    python profiling/check_equivalence.py --impl nosync --task math --mode range_sink_sample_attn --budget 1024
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from profile_decode import SEED, Setup, cache_config  # noqa: E402


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--impl", required=True)
    p.add_argument("--model", default="Qwen/Qwen3-0.6B", help="HF model id")
    p.add_argument("--task", required=True, choices=["math", "gpqa"])
    p.add_argument("--mode", required=True)
    p.add_argument("--budget", required=True, help="token budget, or 'control'")
    p.add_argument("--questions", default="0,1", help="comma list of question indices")
    p.add_argument("--max_new_tokens", type=int, default=1536)
    p.add_argument("--rollouts", type=int, default=None, help="rollouts per question (default: the task's 8)")
    p.add_argument("--out_root", default=HERE)
    return p.parse_args(argv)


def teacher_forced_logits(setup, impl, tokens):
    """Logit summary at every position of `tokens` (rollouts x length) under `impl`."""
    import torch
    from modified.transformers.cache_utils import EvictCache
    from impls import impl_options
    from cuda_graph import GraphedDecode
    torch.manual_seed(SEED)
    opts = impl_options(impl)
    cache = EvictCache(config=setup.model.config, host_cache_len=opts["host_cache_len"],
                       device_q_pos=opts["cuda_graph"], **cache_config(setup.mode, setup.budget))
    decoder = GraphedDecode(setup.model, cache) if opts["cuda_graph"] else None
    p = setup.prompt_len
    top_vals, top_idx = [], []
    with torch.no_grad():
        mask = torch.ones_like(tokens[:, :p])
        for t in range(p, tokens.shape[1]):
            inp = tokens[:, :p] if t == p else tokens[:, t - 1:t]
            if decoder:
                logits = decoder(inp, mask)
            else:
                out = setup.model(inp, attention_mask=mask, past_key_values=cache, use_cache=True, logits_to_keep=1)
                cache, logits = out.past_key_values, out.logits
            mask = torch.cat([mask, torch.ones_like(mask[:, :1])], dim=1)
            v, i = logits[:, -1].float().topk(5, dim=-1)
            top_vals.append(v)
            top_idx.append(i)
    return torch.stack(top_vals, 1), torch.stack(top_idx, 1)  # rollouts x steps x 5


def main(argv=None):
    import torch
    args = parse_args(argv)
    results = []
    for q in [int(x) for x in args.questions.split(",")]:
        # per question: the control budget depends on the prompt length
        setup = Setup(args.task, args.mode, args.budget, q, args.max_new_tokens, args.model, args.rollouts)
        torch.manual_seed(SEED)
        ref = setup.generate("baseline", args.max_new_tokens, ignore_eos=False)  # real stopping
        torch.manual_seed(SEED)
        opt = setup.generate(args.impl, args.max_new_tokens, ignore_eos=False)

        base_v, base_i = teacher_forced_logits(setup, "baseline", ref)
        opt_v, opt_i = teacher_forced_logits(setup, args.impl, ref)
        diff = (base_v - opt_v).abs()

        eos = setup.model.generation_config.eos_token_id
        eos = eos[0] if isinstance(eos, list) else eos
        p = setup.prompt_len
        n = min(ref.shape[1], opt.shape[1])
        gen_ref, gen_opt = ref[:, p:n], opt[:, p:n]
        first_finish = int(((gen_ref == eos).float().argmax(1) + (gen_ref != eos).all(1).float() * gen_ref.shape[1]).min())
        differ = (gen_ref != gen_opt).any(0).nonzero()
        first_diff = int(differ[0]) if len(differ) else None
        results.append({
            "question": q, "prompt_tokens": p, "steps": base_v.shape[1],
            "teacher_forced": {
                "max_abs_logit_diff_top5": float(diff.max()),
                "mean_abs_logit_diff_top5": float(diff.mean()),
                "top1_agreement": float((base_i[..., 0] == opt_i[..., 0]).float().mean()),
            },
            "sampled": {
                "first_step_any_rollout_finished": first_finish,
                "first_differing_step": first_diff,
                "identical_until_first_finish": first_diff is None or first_diff >= first_finish,
                "identical_overall": first_diff is None and ref.shape[1] == opt.shape[1],
            },
        })
        r = results[-1]
        print(f"[{args.impl} vs baseline, {args.task} q{q} {args.mode} {setup.budget}] teacher-forced: "
              f"max |dlogit| {r['teacher_forced']['max_abs_logit_diff_top5']:.3g}, "
              f"top-1 agreement {r['teacher_forced']['top1_agreement']:.4f} | sampled: first diff step "
              f"{first_diff}, first rollout finished at {first_finish}")

    label = f"{args.mode}_{'control' if args.budget == 'control' else args.budget}"
    path = os.path.join(args.out_root, args.impl, f"{args.task}_{label}", "equivalence.json")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump({"against": "baseline", "max_new_tokens": args.max_new_tokens, "seed": SEED,
                   "questions": results}, f, indent=2)
    print(f"-> {path}")


if __name__ == "__main__":
    main()
