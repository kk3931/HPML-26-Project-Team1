from __future__ import annotations

import argparse
import os
from typing import Any

from .adapters import (
    GPQA_REVISION,
    LONGBENCH_REVISION,
    MATH_REVISION,
    load_samples,
    score_response,
)
from .core import (
    MODEL,
    MODEL_REVISION,
    completion_record,
    dry_run_record,
    eligibility_record,
    failure_record,
    manifest_mismatches,
    prepare_sample,
    prepared_manifest,
    read_jsonl,
    run_manifest,
    run_record,
    summary_record,
    write_jsonl,
)

DATASETS = ("longbench-v2", "niah", "math-500", "gpqa-diamond", "shared")
DEFAULT_REVISIONS = {
    "longbench-v2": LONGBENCH_REVISION,
    "math-500": MATH_REVISION,
    "gpqa-diamond": GPQA_REVISION,
    "niah": None,
    "shared": None,
}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate H2O datasets with dense or H2O inference."
    )
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    parser.add_argument("--mode", choices=("dense", "h2o"), required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--pair-with", help="Peer JSONL to verify identical sample prompts")
    parser.add_argument(
        "--profile-out",
        help="Write a Chrome/PyTorch CPU+CUDA trace",
    )
    parser.add_argument("--trial-id", default="0", help="Trial ID")
    parser.add_argument("--task-file",
                        help="shared: the combined sweep's task file (VaSE's data/{task}/test.jsonl)")
    parser.add_argument("--task-name", help="shared: its task (math, gsm8k, aime26, gpqa, planted, ...)")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--sample-id", action="append", default=[])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-model-len", type=int, default=9216)
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument("--dataset-revision")
    parser.add_argument("--model", default=MODEL,
                        help="Hugging Face model id; H2O was validated on the default")
    parser.add_argument("--model-revision", default=None,
                        help=f"default: {MODEL_REVISION} for {MODEL}, else the latest")
    parser.add_argument("--h2o-budget-tokens", type=int, default=2048)
    parser.add_argument("--h2o-observation-window", type=int, default=32)
    parser.add_argument("--h2o-query-batch-size", type=int, default=128)
    parser.add_argument(
        "--prompt-order",
        choices=("question-first", "question-last"),
        default="question-last",
    )
    parser.add_argument("--context-tokens", type=int, default=2048)
    parser.add_argument("--niah-depths", default="10,50,90")
    parser.add_argument("--warmup-runs", type=int, default=0)
    args = parser.parse_args(argv)
    if args.model_revision is None and args.model == MODEL:
        args.model_revision = MODEL_REVISION
    args.sample_id = [
        item for value in args.sample_id
        for item in value.split(",") if item.strip()
    ]
    try:
        args.niah_depths = tuple(int(value) for value in args.niah_depths.split(","))
    except ValueError:
        parser.error("--niah-depths must contain comma-separated integers")
    if args.dataset == "shared" and not (args.task_file and args.task_name):
        parser.error("--dataset shared needs --task-file and --task-name")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if min(args.max_model_len, args.max_new_tokens, args.context_tokens) < 1:
        parser.error("context and output limits must be positive")
    if args.mode == "h2o" and args.h2o_budget_tokens < 1:
        parser.error("--h2o-budget-tokens must be positive")
    if args.h2o_observation_window < 0 or args.h2o_query_batch_size < 1:
        parser.error("invalid H2O observation window or query batch size")
    if any(depth < 0 or depth > 100 for depth in args.niah_depths):
        parser.error("NIAH depths must be between 0 and 100")
    if args.dataset not in {"longbench-v2", "niah"} and args.prompt_order != "question-last":
        parser.error("--prompt-order only applies to LongBench v2 and NIAH")
    if args.warmup_runs < 0:
        parser.error("--warmup-runs must be non-negative")
    if args.profile_out and args.dry_run:
        parser.error("--profile-out requires a real generation run")
    if args.profile_out and args.limit != 1:
        parser.error("--profile-out requires --limit 1")
    if args.trial_id.strip() == "":
        parser.error("--trial-id must be non-empty")
    if os.path.exists(args.out) and not args.overwrite:
        parser.error(f"{args.out} already exists; use --overwrite")
    return args


def _missing_sample_records(args, samples) -> list[dict[str, Any]]:
    if not args.sample_id:
        return []
    found = {sample.sample_id for sample in samples}
    return [
        {
            "schema_version": "h2o-eval-v1",
            "record_type": "sample",
            "status": "excluded",
            "dataset": args.dataset,
            "dataset_revision": args.dataset_revision,
            "sample_id": sample_id,
            "prompt_variant": args.prompt_order,
            "trial_id": getattr(args, "trial_id", "0"),
            "errors": [{
                "type": "sample_selection",
                "message": "requested sample was not found in the pinned dataset",
            }],
        }
        for sample_id in args.sample_id if sample_id not in found
    ]


def _prepare(args, tokenizer, samples):
    prepared = []
    exclusions = []
    for sample in samples:
        preflight = sample.metadata.get("preparation_exclusion")
        if preflight is not None:
            exclusions.append({
                "schema_version": "h2o-eval-v1",
                "record_type": "sample",
                "status": "excluded",
                "dataset": sample.dataset,
                "dataset_revision": sample.dataset_revision,
                "sample_id": sample.sample_id,
                "prompt_variant": sample.prompt_variant,
                "trial_id": getattr(args, "trial_id", "0"),
                "prompt_hash": None,
                "input_tokens": None,
                "completion_cap": args.max_new_tokens,
                "required_context_tokens": None,
                "max_model_len": args.max_model_len,
                "errors": [preflight],
            })
            continue
        item = prepare_sample(tokenizer, sample)
        exclusion = eligibility_record(item, args.max_model_len, args.max_new_tokens)
        if exclusion is not None:
            exclusion["trial_id"] = getattr(args, "trial_id", "0")
            exclusions.append(exclusion)
            continue
        prepared.append(item)
        if args.limit is not None and len(prepared) >= args.limit:
            break
    return prepared, exclusions


def _gpu_run(args, prepared, tokenizer):
    import torch
    from zeus.monitor import ZeusMonitor

    from common import build_llm
    from longbench import CacheObserver, measure_generation, phase_timings

    from vllm import SamplingParams

    if not torch.cuda.is_available():
        raise RuntimeError("non-dry-run evaluation requires a CUDA GPU")
    llm = build_llm(
        h2o_budget_tokens=args.h2o_budget_tokens if args.mode == "h2o" else None,
        model=args.model,
        max_model_len=args.max_model_len,
        model_revision=args.model_revision,
        enable_prefix_caching=False,
        disable_log_stats=False,
        h2o_observation_window=args.h2o_observation_window,
        h2o_query_batch_size=args.h2o_query_batch_size,
        h2o_batch_decode_queries=True,
        seed=args.seed,
    )
    observer = CacheObserver(llm)
    monitor = ZeusMonitor(
        gpu_indices=[torch.cuda.current_device()],
        cpu_indices=[],
        sync_execution_with="torch",
    )
    gpu = torch.cuda.get_device_name(torch.cuda.current_device())
    records = []
    try:
        if args.warmup_runs and prepared:
            for _ in range(args.warmup_runs):
                llm.generate(
                    [{"prompt_token_ids": prepared[0].token_ids}],
                    sampling_params=SamplingParams(
                        max_tokens=1, temperature=0.0, seed=args.seed,
                        ignore_eos=False,
                    ),
                    use_tqdm=False,
                )
            torch.cuda.synchronize()
        for item in prepared:
            try:
                request_output, latency, energy, memory = measure_generation(
                    llm,
                    item.token_ids,
                    args.max_new_tokens,
                    monitor,
                    observer,
                    False,
                    args.profile_out,
                    seed=args.seed,
                    profile_full=bool(args.profile_out),
                )
                completion = request_output.outputs[0]
                score = score_response(
                    item.sample.dataset,
                    completion.text,
                    item.sample.reference_answer,
                )
                records.append(completion_record(
                    item,
                    args,
                    completion.text,
                    len(completion.token_ids),
                    completion.finish_reason,
                    score,
                    latency,
                    energy,
                    memory,
                    phase_timings(request_output),
                    gpu,
                ))
            except Exception as error:
                records.append(failure_record(item, error, args))
    finally:
        observer.restore()
    return records, gpu


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        args.model, revision=args.model_revision,
    )
    samples = load_samples(args.dataset, args, tokenizer)
    prepared, exclusions = _prepare(args, tokenizer, samples)
    exclusions.extend(_missing_sample_records(args, samples))
    if not prepared and not exclusions:
        raise RuntimeError("sample selection produced no samples")

    if args.pair_with:
        peer_manifest = run_manifest(read_jsonl(args.pair_with))
        mismatches = manifest_mismatches(prepared_manifest(prepared), peer_manifest)
        if mismatches:
            raise RuntimeError(
                "paired dense/H2O prompt mismatch for: " + ", ".join(mismatches)
            )

    if args.dry_run:
        sample_records = [dry_run_record(item, args) for item in prepared]
        gpu = None
    elif prepared:
        sample_records, gpu = _gpu_run(args, prepared, tokenizer)
    else:
        sample_records = []
        gpu = None

    records = [run_record(args, args.dataset, samples[0].dataset_revision if samples else
                          args.dataset_revision or DEFAULT_REVISIONS[args.dataset],
                          prepared, gpu)]
    records.extend(exclusions)
    records.extend(sample_records)
    summary = summary_record(records, args.mode)
    summary["prompt_pair_mismatches"] = []
    records.append(summary)
    write_jsonl(args.out, records)
    print(
        f"dataset={args.dataset} mode={args.mode} dry_run={args.dry_run} "
        f"eligible={len(prepared)} excluded={summary['excluded_samples']} "
        f"failed={summary['failed_samples']}"
    )
    return 1 if args.profile_out and summary["failed_samples"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
