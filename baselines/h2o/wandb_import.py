#!/usr/bin/env python3
import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics
from typing import Any

RESULTS_DIR = Path(__file__).resolve().parent / "results"
PROJECT = "H2O"
ENTITY = "HPML-26-Project-Team1"
EXPERIMENTS = (
    ("longbench-full-dense.jsonl", "longbench-full dense", "longbench-full", "longbench_dense"),
    ("longbench-full-h2o32.jsonl", "longbench-full H2O-32 original", "longbench-full", "longbench_h2o32"),
    ("longbench-66ebed525-dense-r3.jsonl", "scoring-optimization dense r3", "h2o-scoring-optimization", "opt_dense"),
    ("longbench-66ebed525-decode-before-r3.jsonl", "scoring-optimization H2O immediate r3", "h2o-scoring-optimization", "opt_h2o_immediate"),
    ("longbench-66ebed525-decode-after-r3.jsonl", "scoring-optimization H2O batched r3", "h2o-scoring-optimization", "opt_h2o_batched"),
    ("planted-h2o-full-dense.jsonl", "planted-facts dense", "planted-facts", "planted_dense"),
    ("planted-h2o-full-h2o.jsonl", "planted-facts optimized H2O", "planted-facts", "planted_h2o"),
)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", default=PROJECT)
    parser.add_argument("--entity", default=ENTITY)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding="utf-8") as input_file:
        for line in input_file:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def latest_samples(rows):
    samples = {}
    for row in rows:
        if row.get("record_type") == "sample":
            key = row.get("prompt_id") or row.get("sample_id")
            samples[key] = row
    return samples


def physical_occupancy(sample):
    metrics = sample.get("memory_and_cache_metrics") or {}
    pool = metrics.get("physical_block_pool") or {}
    if "peak_physical_kv_blocks" in sample:
        return sample["peak_physical_kv_blocks"], sample.get("physical_kv_occupancy_fraction")
    return pool.get("peak_used_blocks"), pool.get("peak_block_pool_usage_fraction")


def summary_stats(samples):
    completed = [sample for sample in samples if sample.get("success")]
    correct = [sample for sample in completed if sample.get("correct") is True]
    energy = sum(sample.get("total_gpu_energy_joules", 0) for sample in completed)
    return {
        "samples": len(completed),
        "correct": len(correct),
        "accuracy": len(correct) / len(completed) if completed else None,
        "total_latency_seconds": sum(
            sample.get("total_generation_latency_seconds", 0) for sample in completed
        ),
        "mean_latency_seconds": statistics.mean(
            sample["total_generation_latency_seconds"] for sample in completed
        ) if completed else None,
        "total_gpu_energy_joules": energy,
        "energy_per_correct_joules": energy / len(correct) if correct else None,
        "total_output_tokens": sum(sample.get("output_tokens", 0) for sample in completed),
        "mean_output_tokens": statistics.mean(
            sample["output_tokens"] for sample in completed
        ) if completed else None,
        "peak_physical_kv_blocks_max": max(
            (physical_occupancy(sample)[0] or 0 for sample in completed), default=None
        ),
        "peak_physical_kv_blocks_mean": statistics.mean(
            physical_occupancy(sample)[0] for sample in completed
            if physical_occupancy(sample)[0] is not None
        ) if completed else None,
        "peak_physical_kv_occupancy_max": max(
            (physical_occupancy(sample)[1] or 0 for sample in completed), default=None
        ),
    }


def namespace(prefix, values):
    return {f"{prefix}/{key}": value for key, value in values.items() if value is not None}


def longbench_spec(path, run_row, samples, name, group, comparison_key):
    success = [sample for sample in samples if sample.get("success")]
    untruncated = [sample for sample in success if not sample.get("truncated")]
    truncated = [sample for sample in success if sample.get("truncated")]
    summary = {
        **namespace("untruncated", summary_stats(untruncated)),
        **namespace("truncated_exploratory", summary_stats(truncated)),
        "headline_partition_policy": "Use untruncated and truncated_exploratory metrics separately; no combined headline accuracy is reported.",
        "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "paired_full_samples": len(untruncated) + len(truncated),
    }
    history, table_rows = [], []
    for sample in success:
        blocks, occupancy = physical_occupancy(sample)
        row = {
            "sample_id": sample["sample_id"],
            "partition": "untruncated" if not sample.get("truncated") else "truncated_exploratory",
            "domain": sample.get("domain"),
            "difficulty": sample.get("difficulty"),
            "length": sample.get("length"),
            "correct": bool(sample.get("correct")),
            "prediction": sample.get("prediction"),
            "ground_truth": sample.get("ground_truth"),
            "input_tokens": sample.get("input_tokens"),
            "original_input_tokens": sample.get("original_input_tokens"),
            "output_tokens": sample.get("output_tokens"),
            "total_latency_seconds": sample.get("total_generation_latency_seconds"),
            "prefill_latency_seconds": sample.get("prefill_latency_seconds"),
            "decode_latency_seconds": sample.get("decode_latency_seconds"),
            "gpu_energy_joules": sample.get("total_gpu_energy_joules"),
            "peak_physical_kv_blocks": blocks,
            "peak_physical_kv_occupancy": occupancy,
            "finish_reason": sample.get("finish_reason"),
        }
        history.append(row)
        table_rows.append(row)
    return spec(run_row, name, group, comparison_key, summary, history, table_rows, "longbench_samples")


def optimization_spec(path, run_row, samples, name, group, comparison_key):
    sample = samples[0]
    repetitions = sample.get("repetition_results") or []
    history, summary_values, table_rows = [], {}, []
    phase_fields = (
        "latency_seconds", "prefill_latency_seconds", "decode_latency_seconds",
        "gpu_energy_joules",
    )
    for index, repetition in enumerate(repetitions, 1):
        pool = ((repetition.get("metrics") or {}).get("physical_block_pool") or {})
        row = {
            "repetition": index,
            "sample_id": sample["sample_id"],
            "correct": bool(repetition.get("prediction") == sample.get("ground_truth")),
            "prediction": repetition.get("prediction"),
            "ground_truth": sample.get("ground_truth"),
            "output_tokens": repetition.get("output_tokens"),
            "total_latency_seconds": repetition.get("latency_seconds"),
            "prefill_latency_seconds": repetition.get("prefill_latency_seconds"),
            "decode_latency_seconds": repetition.get("decode_latency_seconds"),
            "gpu_energy_joules": repetition.get("gpu_energy_joules"),
            "peak_physical_kv_blocks": pool.get("peak_used_blocks"),
            "peak_physical_kv_occupancy": pool.get("peak_block_pool_usage_fraction"),
        }
        history.append(row)
        table_rows.append(row)
    for output_name, field in zip(
        ("total_latency_seconds", "prefill_latency_seconds", "decode_latency_seconds", "gpu_energy_joules"),
        phase_fields,
    ):
        values = [repetition[field] for repetition in repetitions if repetition.get(field) is not None]
        summary_values[f"{output_name}/mean"] = statistics.mean(values) if values else None
        summary_values[f"{output_name}/std"] = statistics.stdev(values) if len(values) > 1 else None
    correct = sum(row["correct"] for row in history)
    energy = sum(row["gpu_energy_joules"] for row in history if row.get("gpu_energy_joules") is not None)
    summary = {
        **{key: value for key, value in summary_values.items() if value is not None},
        "repetitions": len(repetitions),
        "accuracy": correct / len(history) if history else None,
        "energy_per_correct_joules": energy / correct if correct else None,
        "output_tokens/mean": statistics.mean(row["output_tokens"] for row in history),
        "input_token_ids_sha256": sample.get("input_token_ids_sha256"),
        "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }
    return spec(run_row, name, group, comparison_key, summary, history, table_rows, "optimization_repetitions")


def planted_spec(path, run_row, samples, name, group, comparison_key):
    completed = [sample for sample in samples if sample.get("success")]
    summary = {"source_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    by_position = {}
    history, table_rows = [], []
    for position in ("early", "middle", "late"):
        selected = [sample for sample in completed if sample.get("fact_position") == position]
        correct = sum(sample.get("exact_match") is True for sample in selected)
        energy = sum(sample.get("gpu_energy_joules", 0) for sample in selected)
        values = {
            "samples": len(selected),
            "correct": correct,
            "accuracy": correct / len(selected) if selected else None,
            "total_gpu_energy_joules": energy,
            "energy_per_correct_retrieval_joules": energy / correct if correct else None,
            "total_output_tokens": sum(sample.get("output_tokens", 0) for sample in selected),
            "mean_output_tokens": statistics.mean(sample["output_tokens"] for sample in selected) if selected else None,
            "mean_peak_physical_kv_blocks": statistics.mean(sample["peak_physical_kv_blocks"] for sample in selected) if selected else None,
        }
        by_position[position] = values
        summary.update(namespace(f"retrieval/{position}", values))
    overall_correct = sum(sample.get("exact_match") is True for sample in completed)
    total_energy = sum(sample.get("gpu_energy_joules", 0) for sample in completed)
    summary.update({
        "retrieval/overall/samples": len(completed),
        "retrieval/overall/correct": overall_correct,
        "retrieval/overall/accuracy": overall_correct / len(completed) if completed else None,
        "retrieval/overall/total_gpu_energy_joules": total_energy,
        "retrieval/overall/energy_per_correct_joules": total_energy / overall_correct if overall_correct else None,
        "retrieval/overall/total_output_tokens": sum(sample.get("output_tokens", 0) for sample in completed),
        "retrieval/overall/mean_latency_seconds": statistics.mean(sample["latency_seconds"] for sample in completed),
        "retrieval/overall/peak_physical_kv_blocks_max": max(sample["peak_physical_kv_blocks"] for sample in completed),
    })
    for sample in completed:
        row = {
            "prompt_id": sample["prompt_id"],
            "source_document_id": sample["source_document_id"],
            "position": sample["fact_position"],
            "input_tokens": sample["input_tokens"],
            "original_document_tokens": sample["original_document_tokens"],
            "expected_code": sample["expected_code"],
            "extracted_code": sample.get("extracted_code"),
            "exact_match": bool(sample.get("exact_match")),
            "output_tokens": sample["output_tokens"],
            "latency_seconds": sample["latency_seconds"],
            "gpu_energy_joules": sample["gpu_energy_joules"],
            "finish_reason": sample["finish_reason"],
            "peak_physical_kv_blocks": sample["peak_physical_kv_blocks"],
            "peak_physical_kv_occupancy": sample.get("physical_kv_occupancy_fraction"),
        }
        history.append(row)
        table_rows.append(row)
    return spec(run_row, name, group, comparison_key, summary, history, table_rows, "planted_fact_samples")


def spec(run_row, name, group, comparison_key, summary, history, table_rows, table_name):
    config = {
        **{key: value for key, value in run_row.items() if key not in {"record_type", "requested_sample_ids", "eligible_sample_ids", "ineligible_sample_ids", "prompt_ids", "prompt_hashes"}},
        "experiment_group": group,
        "comparison_key": comparison_key,
        "source_file": run_row.get("source_file"),
    }
    return {
        "name": name,
        "group": group,
        "tags": [group, comparison_key, run_row.get("mode", "unknown")],
        "config": config,
        "summary": summary,
        "history": history,
        "table_rows": table_rows,
        "table_name": table_name,
    }


def build_specs():
    specs = []
    for filename, name, group, comparison_key in EXPERIMENTS:
        path = RESULTS_DIR / filename
        rows = load_jsonl(path)
        run_row = next(row for row in rows if row.get("record_type") == "run")
        run_row = {**run_row, "source_file": filename}
        samples = list(latest_samples(rows).values())
        if filename.startswith("longbench-full-"):
            item = longbench_spec(path, run_row, samples, name, group, comparison_key)
        elif filename.startswith("longbench-66ebed525"):
            item = optimization_spec(path, run_row, samples, name, group, comparison_key)
        else:
            item = planted_spec(path, run_row, samples, name, group, comparison_key)
        specs.append((path, item))
    return specs


def print_dry_run(specs):
    for path, item in specs:
        print(json.dumps({
            "source": str(path),
            "name": item["name"],
            "group": item["group"],
            "samples_or_repetitions": len(item["history"]),
            "summary": item["summary"],
        }, ensure_ascii=False, indent=2))


def upload(specs, entity, project, overwrite):
    import wandb

    if not entity:
        api = wandb.Api()
        entity = api.default_entity
    if not entity:
        raise RuntimeError("No W&B entity is configured; pass --entity or set a logged-in default entity")

    for path, item in specs:
        api = wandb.Api()
        try:
            existing = list(api.runs(
                f"{entity}/{project}",
                filters={"config.source_file": path.name},
            ))
        except ValueError as exc:
            if "could not find project" not in str(exc).lower():
                raise
            existing = []
        if existing and not overwrite:
            print(f"skip {item['name']} (already uploaded)")
            continue
        for old in existing:
            old.delete()
        run = wandb.init(
            entity=entity,
            project=project,
            name=item["name"],
            group=item["group"],
            tags=item["tags"],
            config=item["config"],
            job_type="result_import",
            settings=wandb.Settings(
                disable_git=True,
                disable_code=True,
                save_code=False,
                console="off",
                x_disable_meta=True,
                x_disable_stats=True,
                x_disable_machine_info=True,
            ),
            reinit="create_new",
        )
        for step, row in enumerate(item["history"]):
            run.log({key: value for key, value in row.items() if value is not None}, step=step)
        if item["table_rows"]:
            columns = list(dict.fromkeys(key for row in item["table_rows"] for key in row))
            run.log({item["table_name"]: wandb.Table(
                columns=columns,
                data=[[row.get(column) for column in columns] for row in item["table_rows"]],
            )})
        for key, value in item["summary"].items():
            run.summary[key] = value
        artifact = wandb.Artifact(
            name=f"{Path(path).stem}-source-jsonl",
            type="benchmark-results",
        )
        artifact.add_file(str(path))
        run.log_artifact(artifact)
        run.finish()
        print(f"uploaded {item['name']}")
    return entity, f"https://forge.coreweave.com/wandb/{entity}/{project}"


def main():
    args = parse_args()
    specs = build_specs()
    if args.dry_run:
        print_dry_run(specs)
        return
    entity, url = upload(specs, args.entity, args.project, args.overwrite)
    print(json.dumps({"entity": entity, "project": args.project, "url": url, "runs": [item["name"] for _, item in specs]}))


if __name__ == "__main__":
    main()
