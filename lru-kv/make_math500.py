"""Write MATH-500 to data/math500.jsonl, so every run and teammate uses the same file.

    uv run python lru-kv/make_math500.py
"""

from __future__ import annotations

import json
from pathlib import Path

from datasets import load_dataset

out = Path(__file__).parent / "data" / "math500.jsonl"
ds = load_dataset("HuggingFaceH4/MATH-500", split="test")
with open(out, "w", encoding="utf-8") as f:
    for r in ds:
        f.write(json.dumps({
            "_id": r["unique_id"], "problem": r["problem"], "answer": r["answer"],
            "subject": r["subject"], "level": int(r["level"]),
        }, ensure_ascii=False) + "\n")
print(f"{len(ds)} problems -> {out}")
