from __future__ import annotations

import json
import os
from collections import Counter, defaultdict
from typing import Any, Iterable


def summarize_eviction_events(events: Iterable[dict[str, int]]) -> dict[str, Any]:
    """Aggregate logical KV eviction events.

    A logical KV entry is one cached token position in one compressed layer
    and head-group. An event's denominator is the live logical entry count
    immediately before that compaction; repeated events are aggregated by
    ``sum(removed_entries) / sum(cached_entries_before)``. Physical paged-cache
    blocks are intentionally not inputs to this calculation.
    """
    normalized = []
    for event in events:
        before = int(event["cached_entries_before"])
        removed = int(event["removed_entries"])
        if before < 0 or removed < 0 or removed > before:
            raise ValueError(
                "invalid logical eviction event: removed entries must be "
                f"within [0, cached_entries_before], got {event}"
            )
        normalized.append({
            "cached_entries_before": before,
            "removed_entries": removed,
        })
    before = sum(event["cached_entries_before"] for event in normalized)
    removed = sum(event["removed_entries"] for event in normalized)
    eviction_events = [event for event in normalized if event["removed_entries"]]
    return {
        "actual_eviction_ratio": removed / before if before else 0.0,
        "actual_evicted_logical_entries": removed,
        "pre_eviction_cached_entries": before,
        "eviction_event_count": len(eviction_events),
        "compaction_decision_event_count": len(normalized),
        "unit": "cached token positions per compressed layer and head-group",
        "aggregation": (
            "sum(removed_entries) / sum(cached_entries_before) across "
            "events with an actual compaction decision"
        ),
    }


def summarize_profile_trace(path: str) -> dict[str, Any]:
    """Extract only directly observed Chrome/PyTorch trace facts."""
    with open(path, encoding="utf-8") as trace_file:
        trace = json.load(trace_file)
    events = trace.get("traceEvents", [])
    kernel_events = [
        event for event in events
        if event.get("ph") == "X"
        and str(event.get("cat", "")).lower() in {
            "kernel", "gpu_kernel", "cuda_kernel",
        }
        and isinstance(event.get("dur"), (int, float))
    ]
    launch_events = [
        event for event in events
        if event.get("ph") == "X"
        and "cudalaunchkernel" in str(event.get("name", "")).lower()
        and isinstance(event.get("dur"), (int, float))
    ]
    kernels_by_name: dict[str, dict[str, int | float]] = defaultdict(
        lambda: {"count": 0, "total_duration_us": 0.0, "max_duration_us": 0.0}
    )
    for event in kernel_events:
        duration = float(event["dur"])
        item = kernels_by_name[str(event.get("name", "unnamed"))]
        item["count"] += 1
        item["total_duration_us"] += duration
        item["max_duration_us"] = max(item["max_duration_us"], duration)
    kv_ranges: Counter[str] = Counter()
    kv_time_us: Counter[str] = Counter()
    for event in events:
        name = str(event.get("name", ""))
        if name in {
            "h2o/query_scoring",
            "h2o/score_accumulation",
            "h2o/kv_compaction",
        } and event.get("ph") == "X" and isinstance(event.get("dur"), (int, float)):
            kv_ranges[name] += 1
            kv_time_us[name] += float(event["dur"])
    top_kernels = sorted(
        (
            {"name": name, **values}
            for name, values in kernels_by_name.items()
        ),
        key=lambda item: item["total_duration_us"],
        reverse=True,
    )[:20]
    return {
        "trace_output_path": os.path.abspath(path),
        "trace_format": "chrome_json",
        "cuda_kernel_events": len(kernel_events),
        "cuda_kernel_time_us": sum(
            float(event["dur"]) for event in kernel_events
        ),
        "cuda_kernel_launch_count": len(launch_events) if launch_events else None,
        "cuda_kernel_launch_count_reason": (
            None if launch_events else
            "No CUDA runtime cudaLaunchKernel events were present in the trace"
        ),
        "top_cuda_kernels": top_kernels,
        "kv_operation_ranges": {
            name: {
                "count": count,
                "cpu_range_duration_us": kv_time_us[name],
            }
            for name, count in sorted(kv_ranges.items())
        },
        "prefill_decode_kernel_attribution": None,
        "prefill_decode_kernel_attribution_reason": (
            "Request timings are available, but the trace has no stable "
            "per-request prefill/decode range boundary for kernel attribution"
        ),
    }


def energy_metrics(
    energy_joules: float | None,
    output_tokens: int,
    correct: bool | None,
) -> dict[str, float | None]:
    return {
        "gpu_energy_joules": energy_joules,
        "energy_per_generated_token_joules": (
            energy_joules / output_tokens
            if energy_joules is not None and output_tokens > 0
            else None
        ),
        "energy_per_correct_response_joules": (
            energy_joules if energy_joules is not None and correct is True else None
        ),
    }
