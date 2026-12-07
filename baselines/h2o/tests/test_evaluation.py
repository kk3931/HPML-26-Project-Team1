from __future__ import annotations

import argparse
import inspect
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from evaluation import adapters, runner
from evaluation.core import (
    Sample,
    Score,
    apply_chat_template,
    completion_record,
    dry_run_record,
    eligibility_record,
    failure_record,
    hash_token_ids,
    manifest_mismatches,
    prepare_sample,
    prepared_manifest,
    read_jsonl,
    summary_record,
    write_jsonl,
)
from evaluation.metrics import (
    energy_metrics,
    summarize_eviction_events,
    summarize_profile_trace,
)
from evaluation.runner import parse_args


class FakeTokenizer:
    def encode(self, text, add_special_tokens=False):
        return [ord(char) for char in text]

    def decode(self, token_ids, skip_special_tokens=False):
        return "".join(chr(token) for token in token_ids)

    def apply_chat_template(self, messages, add_generation_prompt, return_tensors):
        prompt = "USER=" + messages[0]["content"] + " ASSISTANT="
        return self.encode(prompt)


@pytest.fixture
def tokenizer():
    return FakeTokenizer()


@pytest.fixture
def args():
    return SimpleNamespace(
        dataset="longbench-v2",
        dataset_revision=adapters.LONGBENCH_REVISION,
        mode="dense",
        dry_run=True,
        seed=7,
        limit=None,
        max_model_len=100_000,
        max_new_tokens=64,
        model_revision="model-revision",
        h2o_budget_tokens=2048,
        h2o_observation_window=32,
        h2o_query_batch_size=128,
        prompt_order="question-last",
        sample_id=[],
        context_tokens=512,
        niah_depths=(10, 50, 90),
        warmup_runs=0,
        trial_id="trial-1",
        profile_out=None,
    )


def longbench_row(sample_id="sample-1"):
    return {
        "_id": sample_id,
        "context": "UNCHANGED-CONTEXT-123\nsecond line",
        "question": "What is stored?",
        "choice_A": "Alpha",
        "choice_B": "Beta",
        "choice_C": "Gamma",
        "choice_D": "Delta",
        "answer": "B",
        "domain": "fixture",
        "sub_domain": "fixture",
        "difficulty": "easy",
        "length": "short",
    }


def test_longbench_prompt_variants_preserve_full_content(monkeypatch, args):
    row = longbench_row()
    monkeypatch.setattr(adapters, "_load_hf_rows", lambda *unused, **kw: [row])
    last = adapters.load_longbench_samples(args)[0]
    args.prompt_order = "question-first"
    first = adapters.load_longbench_samples(args)[0]

    for sample in (first, last):
        assert row["context"] in sample.prompt
        for option in ("Alpha", "Beta", "Gamma", "Delta"):
            assert option in sample.prompt
    assert first.prompt.index("Question:") < first.prompt.index(row["context"])
    assert last.prompt.index(row["context"]) < last.prompt.index("What is stored?")
    assert first.reference_answer == last.reference_answer == "B"


def test_longbench_strict_choice_and_ambiguity():
    assert adapters.score_choice("The correct answer is (B).", "B").correct is True
    assert adapters.score_choice("\\boxed{D}", "D").correct is True
    ambiguous = adapters.score_choice("Answer is A or C", "A")
    assert ambiguous.extracted_answer is None
    assert ambiguous.correct is None
    assert "ambiguous" in ambiguous.parse_error


def test_longbench_stable_selection(monkeypatch, args):
    rows = [longbench_row("z"), longbench_row("a"), longbench_row("m")]
    monkeypatch.setattr(adapters, "_load_hf_rows", lambda *unused, **kw: rows)
    first = [sample.sample_id for sample in adapters.load_longbench_samples(args)]
    rows.reverse()
    second = [sample.sample_id for sample in adapters.load_longbench_samples(args)]
    assert first == second


def test_tokenizer_based_eligibility_has_no_hidden_truncation(tokenizer):
    sample = Sample("fixture", "r1", "s1", "x" * 80, "question-last", "A")
    prepared = prepare_sample(tokenizer, sample)
    excluded = eligibility_record(prepared, max_model_len=100, max_new_tokens=20)
    assert excluded["status"] == "excluded"
    assert excluded["input_tokens"] == len(prepared.token_ids)
    assert excluded["required_context_tokens"] == len(prepared.token_ids) + 20
    assert prepared.sample.prompt == "x" * 80


def test_chat_template_exact_token_count_and_hash(tokenizer):
    token_ids, rendered = apply_chat_template(tokenizer, "abc")
    assert len(token_ids) == len("USER=abc ASSISTANT=")
    assert rendered == "USER=abc ASSISTANT="
    assert hash_token_ids(token_ids) == hash_token_ids(token_ids)


def test_math_adapter_fields_and_prompt(monkeypatch, args):
    row = {
        "unique_id": "math/1",
        "problem": "Compute one half.",
        "answer": r"\frac{1}{2}",
        "subject": "Algebra",
        "level": 1,
        "solution": "Canonical solution",
    }
    monkeypatch.setattr(adapters, "_load_hf_rows", lambda *unused, **kw: [row])
    sample = adapters.load_math_samples(args)[0]
    assert sample.sample_id == "math/1"
    assert sample.reference_answer == row["answer"]
    assert "\\boxed{}" in sample.prompt
    assert "Compute one half" in sample.prompt


def test_math_equivalence_and_parse_failures():
    assert adapters.score_math(r"Reasoning. $\boxed{\frac{1}{2}}$", "0.5").correct
    assert adapters.score_math(
        r"$\boxed{\left(3, \frac{\pi}{2}\right)}$",
        r"\left( 3, \frac{\pi}{2} \right)",
    ).correct
    parse_failure = adapters.score_math(r"$\boxed{\notavalidexpression{$}}$", "7")
    assert parse_failure.correct is None
    assert parse_failure.parse_error
    assert adapters.score_math("No final answer", "7").correct is None


def gpqa_row(sample_id="record-1"):
    return {
        "Record ID": sample_id,
        "Question": "Which option is scientifically correct?",
        "Correct Answer": "correct scientific answer",
        "Incorrect Answer 1": "incorrect one",
        "Incorrect Answer 2": "incorrect two",
        "Incorrect Answer 3": "incorrect three",
    }


def test_gpqa_adapter_and_stable_shuffle(monkeypatch, args):
    row = gpqa_row()
    monkeypatch.setattr(adapters, "_load_hf_rows", lambda *unused, **kw: [row])
    first = adapters.load_gpqa_samples(args)[0]
    second = adapters.load_gpqa_samples(args)[0]
    assert first == second
    assert first.reference_answer in {"A", "B", "C", "D"}
    assert row["Question"] in first.prompt
    assert all(answer in first.prompt for answer in (
        row["Correct Answer"], row["Incorrect Answer 1"],
        row["Incorrect Answer 2"], row["Incorrect Answer 3"],
    ))


def test_gpqa_shuffle_maps_all_four_correct_letters():
    row = gpqa_row()
    mappings = {}
    for seed in range(200):
        choices, letter = adapters.shuffle_gpqa_answers(row, seed)
        assert choices["ABCD".index(letter)] == row["Correct Answer"]
        mappings[letter] = (seed, choices)
        if len(mappings) == 4:
            break
    assert set(mappings) == {"A", "B", "C", "D"}
    for letter, (_, choices) in mappings.items():
        assert choices["ABCD".index(letter)] == row["Correct Answer"]


def test_niah_variants_share_context_without_revealing_answer(args, tokenizer):
    args.context_tokens = 300
    args.niah_depths = (50,)
    args.prompt_order = "question-last"
    last = adapters.load_niah_samples(args, tokenizer)[0]
    args.prompt_order = "question-first"
    first = adapters.load_niah_samples(args, tokenizer)[0]
    last_context = last.prompt.split("<context>\n", 1)[1].split("\n</context>", 1)[0]
    first_context = first.prompt.split("<context>\n", 1)[1].split("\n</context>", 1)[0]
    assert last_context == first_context
    assert last.reference_answer == first.reference_answer
    assert last.reference_answer not in first.prompt.split("<context>", 1)[0]
    assert first.metadata["needle_fact"] in first_context
    assert first.metadata["actual_context_tokens"] <= args.context_tokens + 2


def test_niah_exact_retrieval_scoring_rejects_ambiguity():
    assert adapters.score_niah("The code is 1234.", "1234").correct is True
    ambiguous = adapters.score_niah("Could be 1234 or 5678", "1234")
    assert ambiguous.correct is None
    assert "ambiguous" in ambiguous.parse_error


def test_dense_h2o_pairing_compares_manifests_only(tokenizer):
    sample = Sample("fixture", "r1", "pair-1", "same prompt", "question-last", "A")
    manifest = prepared_manifest([prepare_sample(tokenizer, sample)])
    assert manifest_mismatches(manifest, manifest) == []
    different = [{**manifest[0], "prompt_hash": "different"}]
    assert manifest_mismatches(manifest, different) == ["pair-1:question-last"]
    missing = []
    assert manifest_mismatches(manifest, missing) == ["pair-1:question-last"]


def test_pair_mismatch_is_rejected_before_gpu_initialization(monkeypatch, tmp_path, tokenizer):
    sample = Sample("math-500", "r1", "pair-1", "same prompt", "math-reasoning", "1")
    prepared = prepare_sample(tokenizer, sample)
    peer = tmp_path / "peer.jsonl"
    write_jsonl(str(peer), [{
        "record_type": "run",
        "sample_manifest": [{**prepared_manifest([prepared])[0], "prompt_hash": "wrong"}],
    }])
    called = False

    def unexpected_gpu_run(*unused):
        nonlocal called
        called = True
        raise AssertionError("GPU runner must not be initialized after a manifest mismatch")

    monkeypatch.setattr("transformers.AutoTokenizer.from_pretrained", lambda *a, **kw: tokenizer)
    monkeypatch.setattr(runner, "load_samples", lambda *a, **kw: [sample])
    monkeypatch.setattr(runner, "_gpu_run", unexpected_gpu_run)
    with pytest.raises(RuntimeError, match="paired dense/H2O prompt mismatch"):
        runner.main([
            "--dataset", "math-500", "--mode", "h2o", "--limit", "1",
            "--max-new-tokens", "64", "--pair-with", str(peer),
            "--out", str(tmp_path / "out.jsonl"),
        ])
    assert called is False


def test_profile_failure_writes_jsonl_and_returns_nonzero(monkeypatch, tmp_path, tokenizer):
    sample = Sample("math-500", "r1", "profile-1", "same prompt", "math-reasoning", "1")
    monkeypatch.setattr("transformers.AutoTokenizer.from_pretrained", lambda *a, **kw: tokenizer)
    monkeypatch.setattr(runner, "load_samples", lambda *a, **kw: [sample])

    def fail_profile(args, current, unused):
        return [failure_record(
            current[0], RuntimeError("profile trace contains no CUDA kernel events"), args
        )], "NVIDIA L4"

    monkeypatch.setattr(runner, "_gpu_run", fail_profile)
    output = tmp_path / "profile-failure.jsonl"
    assert runner.main([
        "--dataset", "math-500", "--mode", "h2o", "--limit", "1",
        "--max-new-tokens", "64", "--profile-out", str(tmp_path / "trace.json"),
        "--out", str(output),
    ]) == 1
    records = read_jsonl(str(output))
    failed = next(record for record in records if record.get("status") == "failed")
    assert "no CUDA kernel events" in failed["errors"][0]["message"]
    assert next(record for record in records if record.get("record_type") == "summary")[
        "failed_samples"
    ] == 1


def test_matching_manifest_preserves_inference_failure(monkeypatch, tmp_path, tokenizer):
    sample = Sample("math-500", "r1", "pair-1", "same prompt", "math-reasoning", "1")
    prepared = prepare_sample(tokenizer, sample)
    peer = tmp_path / "peer.jsonl"
    write_jsonl(str(peer), [{
        "record_type": "run",
        "sample_manifest": prepared_manifest([prepared]),
    }])
    monkeypatch.setattr("transformers.AutoTokenizer.from_pretrained", lambda *a, **kw: tokenizer)
    monkeypatch.setattr(runner, "load_samples", lambda *a, **kw: [sample])

    def fail_inference(args, current, unused):
        return [failure_record(current[0], RuntimeError("generation failed"), args)], "NVIDIA L4"

    monkeypatch.setattr(runner, "_gpu_run", fail_inference)
    output = tmp_path / "out.jsonl"
    assert runner.main([
        "--dataset", "math-500", "--mode", "h2o", "--limit", "1",
        "--max-new-tokens", "64", "--pair-with", str(peer),
        "--out", str(output),
    ]) == 0
    records = read_jsonl(str(output))
    failed = next(record for record in records if record.get("status") == "failed")
    assert failed["prompt_hash"] == prepared.prompt_hash
    assert failed["errors"][0]["message"] == "generation failed"


def test_longbench_preflight_skips_provably_overlength_tokenization(monkeypatch, args):
    class PreflightTokenizer(FakeTokenizer):
        def get_vocab(self):
            return {"ab": 0, "cd": 1}

        def convert_tokens_to_string(self, tokens):
            return "".join(tokens)

        def apply_chat_template(self, *unused, **kwargs):
            raise AssertionError("provably overlength prompt must not be tokenized")

    row = longbench_row()
    row["context"] = "x" * 1000
    args.max_model_len = 20
    args.max_new_tokens = 5
    monkeypatch.setattr(adapters, "_load_hf_rows", lambda *unused, **kw: [row])
    samples = adapters.load_longbench_samples(args, PreflightTokenizer())
    prepared, exclusions = runner._prepare(args, PreflightTokenizer(), samples)
    assert prepared == []
    assert len(exclusions) == 1
    excluded = exclusions[0]
    assert excluded["input_tokens"] is None
    assert excluded["prompt_hash"] is None
    assert excluded["required_context_tokens"] is None
    assert excluded["errors"][0]["type"] == "context_length_preflight"


def test_measure_generation_uses_configured_seed(monkeypatch):
    import longbench

    signature = inspect.signature(longbench.measure_generation)
    assert signature.parameters["seed"].default == 0
    captured = {}

    class FakeParams:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    class FakeMonitor:
        def begin_window(self, unused):
            pass

        def end_window(self, unused):
            return SimpleNamespace(gpu_energy={0: 1.5})

    class FakeObserver:
        def reset(self):
            pass

        def snapshot(self):
            return {}

    class FakeEngine:
        step = lambda self: None

    class FakeLLM:
        llm_engine = SimpleNamespace(step=FakeEngine().step)

        def generate(self, prompts, sampling_params, use_tqdm):
            return [SimpleNamespace(outputs=[SimpleNamespace(text="", token_ids=[])])]

    monkeypatch.setattr(longbench, "SamplingParams", FakeParams)
    monkeypatch.setattr(longbench, "memory_snapshot", lambda: {
        "pytorch_allocated_bytes": 0,
        "pytorch_reserved_bytes": 0,
    })
    monkeypatch.setattr(longbench.torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(longbench.torch.cuda, "reset_peak_memory_stats", lambda: None)
    monkeypatch.setattr(longbench.torch.cuda, "max_memory_allocated", lambda: 1)
    monkeypatch.setattr(longbench.torch.cuda, "max_memory_reserved", lambda: 1)
    longbench.measure_generation(
        FakeLLM(), [1, 2], 4, FakeMonitor(), FakeObserver(), False, None, seed=37,
    )
    assert captured["seed"] == 37


def test_status_records_and_jsonl_schema(tokenizer, args, tmp_path):
    sample = Sample("fixture", "r1", "state-1", "prompt", "question-last", "A")
    prepared = prepare_sample(tokenizer, sample)
    excluded = eligibility_record(prepared, 1, 1)
    failed = failure_record(prepared, RuntimeError("boom"), args)
    completed = completion_record(
        prepared, args, "A", 4, "stop", Score("A", True), 1.0, 2.0, {}, {}, "NVIDIA L4",
    )
    capped = completion_record(
        prepared, args, "A", args.max_new_tokens, "length", Score("A", True),
        1.0, 2.0, {}, {}, "NVIDIA L4",
    )
    records = [excluded, failed, completed, capped]
    assert [record["status"] for record in records] == [
        "excluded", "failed", "completed", "output-capped"
    ]
    for record in records:
        assert record["schema_version"] == "h2o-eval-v1"
        assert record["record_type"] == "sample"
        assert "errors" in record
    path = tmp_path / "records.jsonl"
    write_jsonl(str(path), records)
    assert read_jsonl(str(path)) == records


def test_summary_never_reports_energy_per_correct_without_correct_answers():
    record = {
        "record_type": "sample",
        "status": "completed",
        "correct": False,
        "gpu_energy_joules": 10.0,
        "output_tokens": 5,
    }
    summary = summary_record([record], "dense")
    assert summary["energy_per_correct_joules"] is None


def test_logical_eviction_ratio_zero_and_repeated_compactions():
    assert summarize_eviction_events([])["actual_eviction_ratio"] == 0.0
    summary = summarize_eviction_events([
        {"cached_entries_before": 100, "removed_entries": 20},
        {"cached_entries_before": 50, "removed_entries": 10},
        {"cached_entries_before": 40, "removed_entries": 0},
    ])
    assert summary["actual_evicted_logical_entries"] == 30
    assert summary["pre_eviction_cached_entries"] == 190
    assert summary["actual_eviction_ratio"] == pytest.approx(30 / 190)
    assert summary["eviction_event_count"] == 2
    assert summary["compaction_decision_event_count"] == 3
    assert "blocks" not in summary["unit"].lower()


def test_eviction_ratio_rejects_impossible_event():
    with pytest.raises(ValueError, match="invalid logical eviction event"):
        summarize_eviction_events([
            {"cached_entries_before": 10, "removed_entries": 11},
        ])


def test_energy_metrics_and_aggregate_zero_token_cases():
    metrics = energy_metrics(20.0, 5, True)
    assert metrics["energy_per_generated_token_joules"] == 4.0
    assert metrics["energy_per_correct_response_joules"] == 20.0
    assert energy_metrics(20.0, 0, False)["energy_per_generated_token_joules"] is None

    records = [
        {"record_type": "run", "trial_id": "trial-7", "dataset": "math-500",
         "prompt_order": "question-last", "inference_config": {
             "gpu": "NVIDIA L4", "compression": {"budget_tokens": 2048,
             "observation_window": 0}}},
        {"record_type": "sample", "status": "completed", "correct": True,
         "gpu_energy_joules": 10.0, "output_tokens": 5,
         "actual_evicted_logical_entries": 20,
         "pre_eviction_cached_entries": 100, "eviction_event_count": 1,
         "actual_reclaimed_physical_blocks": 4},
        {"record_type": "sample", "status": "output-capped", "correct": False,
         "gpu_energy_joules": 5.0, "output_tokens": 2,
         "actual_evicted_logical_entries": 10,
         "pre_eviction_cached_entries": 50, "eviction_event_count": 1,
         "actual_reclaimed_physical_blocks": 2},
    ]
    summary = summary_record(records, "h2o")
    assert summary["correct_answers"] == 1
    assert summary["incorrect_answers"] == 1
    assert summary["actual_eviction_ratio"] == pytest.approx(30 / 150)
    assert summary["actual_reclaimed_physical_blocks"] == 6
    assert summary["energy_per_generated_token_joules"] == pytest.approx(15 / 7)
    assert summary["energy_per_correct_joules"] == 15.0
    assert summary["h2o_budget_tokens"] == 2048
    assert set(summary["by_trial"]) == {"trial-7"}


def test_trial_summaries_remain_separate():
    def run(trial_id):
        return summary_record([
            {"record_type": "run", "trial_id": trial_id, "dataset": "niah",
             "prompt_order": "question-first", "inference_config": {}},
            {"record_type": "sample", "status": "completed", "correct": True,
             "gpu_energy_joules": 1.0, "output_tokens": 1},
        ], "dense")

    first = run("trial-1")
    second = run("trial-2")
    assert set(first["by_trial"]) == {"trial-1"}
    assert set(second["by_trial"]) == {"trial-2"}


def test_profile_trace_summary_reports_observable_cuda_and_nulls(tmp_path):
    trace = tmp_path / "trace.json"
    trace.write_text(json.dumps({"traceEvents": [
        {"ph": "X", "cat": "kernel", "name": "gemm_kernel", "dur": 12.5},
        {"ph": "X", "cat": "kernel", "name": "gemm_kernel", "dur": 7.5},
        {"ph": "X", "cat": "cuda_runtime", "name": "cudaLaunchKernel", "dur": 1.0},
        {"ph": "X", "cat": "user_annotation", "name": "h2o/kv_compaction", "dur": 4.0},
    ]}), encoding="utf-8")
    summary = summarize_profile_trace(str(trace))
    assert summary["cuda_kernel_events"] == 2
    assert summary["cuda_kernel_time_us"] == 20.0
    assert summary["cuda_kernel_launch_count"] == 1
    assert summary["kv_operation_ranges"]["h2o/kv_compaction"]["count"] == 1
    assert summary["prefill_decode_kernel_attribution"] is None
    assert "no stable" in summary["prefill_decode_kernel_attribution_reason"]


def test_profile_cli_requires_one_real_sample_and_records_metadata(tmp_path, args, tokenizer):
    profile = tmp_path / "profile.json"
    parsed = parse_args([
        "--dataset", "niah", "--mode", "h2o", "--limit", "1",
        "--max-new-tokens", "64", "--profile-out", str(profile),
        "--trial-id", "trial-3", "--out", str(tmp_path / "out.jsonl"),
    ])
    assert parsed.profile_out == str(profile)
    assert parsed.trial_id == "trial-3"
    with pytest.raises(SystemExit):
        parse_args([
            "--dataset", "niah", "--mode", "h2o", "--dry-run", "--limit", "1",
            "--profile-out", str(profile), "--out", str(tmp_path / "dry.jsonl"),
        ])

    sample = Sample("fixture", "r1", "state-1", "prompt", "question-last", "A")
    prepared = prepare_sample(tokenizer, sample)
    memory = {
        "peak_pytorch_allocated_bytes": 123,
        "logical_kv_eviction": summarize_eviction_events([
            {"cached_entries_before": 10, "removed_entries": 2},
        ]),
        "physical_block_pool": {
            "configured_blocks_excluding_null": 100,
            "peak_used_blocks": 20,
            "compression_freed_blocks": 3,
        },
        "profiling": {
            "enabled": True,
            "trace_output_path": str(profile),
            "cuda_kernel_events": 4,
        },
    }
    args.profile_out = str(profile)
    args.trial_id = "trial-3"
    record = completion_record(
        prepared, args, "A", 4, "stop", Score("A", True), 2.0,
        8.0, memory, {}, "NVIDIA L4",
    )
    assert record["actual_eviction_ratio"] == 0.2
    assert record["actual_reclaimed_physical_blocks"] == 3
    assert record["trial_id"] == "trial-3"
    assert record["measurement_perturbed_by_profiling"] is True
    assert record["profiling"]["cuda_kernel_events"] == 4
    assert record["energy_per_generated_token_joules"] == 2.0


def test_cli_validates_phase3_controls(tmp_path):
    path = tmp_path / "out.jsonl"
    parsed = parse_args([
        "--dataset", "niah", "--mode", "h2o", "--dry-run", "--limit", "1",
        "--prompt-order", "question-first", "--max-new-tokens", "64",
        "--h2o-observation-window", "0", "--out", str(path),
    ])
    assert parsed.dataset == "niah"
    assert parsed.h2o_observation_window == 0
    assert parsed.max_new_tokens == 64

    with pytest.raises(SystemExit):
        parse_args([
            "--dataset", "math-500", "--mode", "dense", "--dry-run",
            "--prompt-order", "question-first", "--out", str(path),
        ])
