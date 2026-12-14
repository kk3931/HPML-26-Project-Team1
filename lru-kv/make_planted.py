#!/usr/bin/env python3
"""Planted facts: a made-up fact hidden at a known depth in a long document, asked as a 4-option question.

A full cache should answer nearly every prompt and closed book about 25%, so an eviction policy's losses,
and the gap between policies, show clearly with about 120 prompts (LongBench v2 can't show them: there the
full cache barely beats guessing).

Shared benchmark code: copied unchanged from scissorhands-kv (Daniel) so both arms score the
same prompts. Same seed and tokenizer give the same file; check the printed sha256 matches his.

usage: uv run python make_planted.py --out data/planted_v1.jsonl
       uv run python eval_longbench_v2.py --data_file data/planted_v1.jsonl --mode choice --out results/X.jsonl

Rows use LongBench v2's fields (context, question, choice_A..D, answer, domain, sub_domain, difficulty,
length), plus depth (percent), target_len (haystack tokens) and needle_token_pos. The same seed and
tokenizer always give the same file; its sha256 is printed so a run can be matched to its data.
"""
import argparse
import hashlib
import json
import os
import random
import re

LENGTHS = (4000, 8000, 16000, 31500)          # haystack tokens; 31,500 + the template stays under 32,000
DEPTHS = (0, 20, 40, 60, 80, 100)              # percent of the way through the document
NEEDLES_PER_CELL = 5
# Prose only: code, tables and dialogue read differently around an inserted sentence.
PROSE = {"Academic", "Literary", "Detective", "Governmental", "Legal", "Financial"}
PREFIX_CHARS = 200_000                        # enough text for the longest haystack; far quicker to tokenize

NAMES = ["Halvorsen", "Okonkwo", "Varga", "Thistlewood", "Marchetti", "Ilunga", "Brannigan", "Sørlie",
         "Achterberg", "Quennell", "Delacroix-Lund", "Mbeki-Tran", "Ostrowski", "Fairweather", "Kalinda",
         "Pettersson", "Azevedo", "Lindqvist", "Nakamura-Byrne", "Orsolya"]
THINGS = ["archive", "greenhouse", "observatory", "boathouse", "foundry", "apiary", "chapel", "granary",
          "lighthouse", "workshop", "vineyard", "library annex", "signal tower", "seed vault"]
KINDS = ["storage", "access", "delivery", "inventory", "registration", "maintenance"]


def needle(rng):
    name, thing, kind = rng.choice(NAMES), rng.choice(THINGS), rng.choice(KINDS)
    code = rng.randrange(1000, 10000)
    wrong = set()
    while len(wrong) < 3:
        c = rng.randrange(1000, 10000)
        if c != code:
            wrong.add(c)
    fact = f"The {kind} code for the {name} {thing} is {code}."
    question = f"What is the {kind} code for the {name} {thing}?"
    return fact, question, code, sorted(wrong)


def sentence_end_near(text, pos, window=400):
    """The end of the sentence closest to pos (just after '. ', '? ' or '! '), or pos if none is near."""
    if pos <= 0 or pos >= len(text):
        return max(0, min(pos, len(text)))
    lo, hi = max(0, pos - window), min(len(text), pos + window)
    ends = [m.end() for m in re.finditer(r"[.!?][\"')\]]?\s+", text[lo:hi])]
    if not ends:
        return pos
    return lo + min(ends, key=lambda e: abs(lo + e - pos))


def haystacks(docs, tok):
    """[(source id, token ids)] for prose documents, longest first, each cut to PREFIX_CHARS."""
    out = []
    for d in docs:
        if d["sub_domain"] in PROSE:
            out.append((d["_id"], tok.encode(d["context"][:PREFIX_CHARS], add_special_tokens=False)))
    out.sort(key=lambda x: (-len(x[1]), x[0]))
    return out


def build(docs, tok, seed=0):
    pool = haystacks(docs, tok)
    cells = [(L, d, k) for L in LENGTHS for d in DEPTHS for k in range(NEEDLES_PER_CELL)]
    # Each letter correct for exactly a quarter of the prompts, independent of length and depth.
    letters = list("ABCD" * (len(cells) // 4)) + list("ABCD"[: len(cells) % 4])
    random.Random(f"{seed}-letters").shuffle(letters)
    rows = []
    for (L, depth, k), letter in zip(cells, letters):
        rng = random.Random(f"{seed}-{L}-{depth}-{k}")
        candidates = [p for p in pool if len(p[1]) >= L]
        if not candidates:
            raise SystemExit(f"no prose document has {L} tokens")
        src, ids = rng.choice(candidates)
        hay = tok.decode(ids[:L], skip_special_tokens=True)
        ends = [m.end() for m in re.finditer(r"[.!?][\"')\]]?\s", hay[-2000:])]
        if ends:                                    # end on a whole sentence, not mid-word
            hay = hay[: len(hay) - 2000 + ends[-1]].rstrip() if len(hay) > 2000 else hay[: ends[-1]].rstrip()
        fact, question, code, wrong = needle(rng)
        while str(code) in hay:                     # the answer must come only from the needle
            fact, question, code, wrong = needle(rng)
        target = round(depth / 100 * L)
        cut = len(tok.decode(ids[:target], skip_special_tokens=True))
        cut = 0 if depth == 0 else len(hay) if depth == 100 else sentence_end_near(hay, cut)
        before, after = hay[:cut].rstrip(), hay[cut:].lstrip()
        context = " ".join(s for s in (before, fact, after) if s)
        pos = len(tok.encode(before + (" " if before else ""), add_special_tokens=False))
        options = list(wrong)
        options.insert("ABCD".index(letter), code)
        rows.append({
            "_id": f"planted-{L}-{depth}-{k}", "domain": "planted", "sub_domain": f"depth {depth}%",
            "difficulty": "easy", "length": "short" if L <= 8000 else "medium" if L <= 16000 else "long",
            "question": question, "context": context,
            **{f"choice_{c}": str(o) for c, o in zip("ABCD", options)},
            "answer": letter, "depth": depth, "target_len": L, "needle_token_pos": pos, "source_id": src,
        })
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tokenizer", default="Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--dataset_revision", default=None, help="LongBench v2 commit for the haystacks")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="data/planted_v1.jsonl")
    a = ap.parse_args(argv)
    from datasets import load_dataset
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.tokenizer)
    docs = load_dataset("THUDM/LongBench-v2", split="train",
                        **({"revision": a.dataset_revision} if a.dataset_revision else {}))
    rows = build(docs, tok, a.seed)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    text = "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows)
    with open(a.out, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    print(f"{len(rows)} prompts -> {a.out}  sha256 {hashlib.sha256(text.encode()).hexdigest()}")


if __name__ == "__main__":
    main()
