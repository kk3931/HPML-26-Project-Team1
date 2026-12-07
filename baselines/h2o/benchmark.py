import argparse
import json
import os
import statistics
import subprocess
import sys
import time

from common import OUTPUT_TOKENS, build_llm, generate, make_prompt_token_ids

RESULT_PREFIX = "H2O_BENCHMARK_RESULT="


def measure_mode(mode: str, runs: int) -> None:
    llm = build_llm(h2o_budget_tokens=2048 if mode == "h2o" else None)
    prompt_ids = make_prompt_token_ids(llm)
    generate(llm, prompt_ids, max_tokens=8)

    seconds = []
    for _ in range(runs):
        start = time.perf_counter()
        completion = generate(llm, prompt_ids, OUTPUT_TOKENS)
        seconds.append(time.perf_counter() - start)
        if len(completion.token_ids) != OUTPUT_TOKENS:
            raise RuntimeError(
                f"{mode} generated {len(completion.token_ids)} tokens, "
                f"expected {OUTPUT_TOKENS}")
    print(RESULT_PREFIX + json.dumps({"mode": mode, "seconds": seconds}), flush=True)


def run_child(mode: str, runs: int) -> list[float]:
    print(f"Starting {mode} timing process", flush=True)
    process = subprocess.Popen(
        [sys.executable, __file__, "--child", mode, str(runs)],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        env=os.environ.copy(),
    )
    seconds = None
    assert process.stdout is not None
    for line in process.stdout:
        if line.startswith(RESULT_PREFIX):
            seconds = json.loads(line[len(RESULT_PREFIX):])["seconds"]
            print(line.rstrip(), flush=True)
        else:
            print(line, end="", flush=True)
    returncode = process.wait()
    if returncode:
        raise RuntimeError(f"{mode} benchmark process failed ({returncode})")
    if seconds is None:
        raise RuntimeError(f"{mode} process did not emit timing results")
    return seconds


def main() -> None:
    if len(sys.argv) == 4 and sys.argv[1] == "--child":
        measure_mode(sys.argv[2], int(sys.argv[3]))
        return

    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=int, default=3)
    args = parser.parse_args()
    if args.runs < 2:
        raise ValueError("Use at least two runs for an initial comparison")

    dense = run_child("dense", args.runs)
    h2o = run_child("h2o", args.runs)
    for index, (dense_seconds, h2o_seconds) in enumerate(zip(dense, h2o), 1):
        print(f"PAIR {index}: dense={dense_seconds:.3f}s h2o={h2o_seconds:.3f}s")
    for label, values in (("dense", dense), ("h2o", h2o)):
        print(
            f"{label}: mean={statistics.mean(values):.3f}s "
            f"median={statistics.median(values):.3f}s "
            f"stdev={statistics.stdev(values):.3f}s "
            f"runs={[round(value, 3) for value in values]}")
    print("Timing excludes model loading, initialization, compilation, and warmup.")


if __name__ == "__main__":
    main()