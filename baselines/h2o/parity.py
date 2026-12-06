import json
import os
import subprocess
import sys

from common import build_llm, generate, make_prompt_token_ids

RESULT_PREFIX = "H2O_PARITY_RESULT="


def run_child(mode: str) -> dict:
    result = subprocess.run(
        [sys.executable, __file__, "--child", mode],
        check=False,
        capture_output=True,
        text=True,
        env=os.environ.copy(),
    )
    if result.returncode:
        sys.stderr.write(result.stdout)
        sys.stderr.write(result.stderr)
        raise RuntimeError(f"{mode} parity process failed ({result.returncode})")
    for line in reversed(result.stdout.splitlines()):
        if line.startswith(RESULT_PREFIX):
            return json.loads(line[len(RESULT_PREFIX):])
    raise RuntimeError(f"{mode} process did not emit parity results")


def run_mode(mode: str) -> None:
    freed_block_calls = 0
    if mode == "h2o":
        from vllm.v1.core.kv_cache_manager import KVCacheManager

        original_free = KVCacheManager.free_blocks_by_ids

        def count_freed_blocks(self, block_ids, candidate_req_ids=None):
            nonlocal freed_block_calls
            if len(block_ids):
                freed_block_calls += 1
            return original_free(self, block_ids, candidate_req_ids)

        KVCacheManager.free_blocks_by_ids = count_freed_blocks

    llm = build_llm(h2o_budget_tokens=16384 if mode == "h2o" else None)
    prompt_ids = make_prompt_token_ids(llm)
    token_ids = generate(llm, prompt_ids).token_ids
    print(RESULT_PREFIX + json.dumps({
        "mode": mode,
        "prompt_tokens": len(prompt_ids),
        "token_ids": token_ids,
        "physical_free_calls": freed_block_calls,
    }), flush=True)


def main() -> None:
    if len(sys.argv) == 3 and sys.argv[1] == "--child":
        run_mode(sys.argv[2])
        return

    dense = run_child("dense")
    h2o = run_child("h2o")
    if dense["prompt_tokens"] != 8192 or h2o["prompt_tokens"] != 8192:
        raise AssertionError("Parity inputs were not exactly 8,192 tokens")
    dense_tokens = dense["token_ids"]
    h2o_tokens = h2o["token_ids"]
    if len(dense_tokens) != len(h2o_tokens):
        raise AssertionError(
            f"Output lengths differ: dense={len(dense_tokens)}, "
            f"H2O={len(h2o_tokens)}")
    for index, (dense_id, h2o_id) in enumerate(zip(dense_tokens, h2o_tokens)):
        if dense_id != h2o_id:
            raise AssertionError(
                f"Dense/H2O token mismatch at index {index}: "
                f"dense={dense_id}, H2O={h2o_id}; "
                f"H2O physical-free calls={h2o['physical_free_calls']}")
    if h2o["physical_free_calls"]:
        raise AssertionError(
            "H2O parity run unexpectedly reclaimed physical blocks "
            f"({h2o['physical_free_calls']} free calls)")
    print(f"PASS: exact parity for {len(dense_tokens)} output tokens")
    print("PASS: no H2O physical-block reclamation with 16,384-token budget")


if __name__ == "__main__":
    main()