from __future__ import annotations

from dataclasses import dataclass
import random
import re
from typing import Any, Iterable

from .core import Sample, Score, shuffle_stable, stable_sample_order

LONGBENCH_DATASET = "THUDM/LongBench-v2"
LONGBENCH_REVISION = "2b48e494f2c7a2f0af81aae178e05c7e1dde0fe9"
MATH_DATASET = "HuggingFaceH4/MATH-500"
MATH_REVISION = "6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be"
GPQA_DATASET = "Idavidrein/gpqa"
GPQA_REVISION = "83022cefff930aea54f654c0b282e74b9eeda5c6"

CHOICES = ("A", "B", "C", "D")


def _load_hf_rows(dataset: str, split: str, revision: str, name: str | None = None):
    from datasets import load_dataset
    kwargs = {"split": split, "revision": revision, "streaming": True}
    if name is not None:
        kwargs["name"] = name
    return list(load_dataset(dataset, **kwargs))


def _longbench_question_last(row: dict[str, Any]) -> str:
    return (
        "Please read the following text and answer the question below.\n\n"
        f"<text>\n{row['context']}\n</text>\n\n"
        f"What is the correct answer to this question: {row['question']}\n"
        "Choices:\n"
        f"(A) {row['choice_A']}\n(B) {row['choice_B']}\n"
        f"(C) {row['choice_C']}\n(D) {row['choice_D']}\n\n"
        'Format your response as follows: "The correct answer is (insert answer here)".'
    )


def _longbench_question_first(row: dict[str, Any]) -> str:
    return (
        "Question:\n"
        f"{row['question']}\n"
        "Choices:\n"
        f"(A) {row['choice_A']}\n(B) {row['choice_B']}\n"
        f"(C) {row['choice_C']}\n(D) {row['choice_D']}\n\n"
        "Read the complete text below to answer the question.\n\n"
        f"<text>\n{row['context']}\n</text>\n\n"
        "Using the complete text and the choices above, answer with A, B, C, or D."
    )


def _max_decoded_token_bytes(tokenizer) -> int | None:
    if not hasattr(tokenizer, "get_vocab") or not hasattr(
        tokenizer, "convert_tokens_to_string"
    ):
        return None
    maximum = 0
    for token in tokenizer.get_vocab():
        try:
            maximum = max(
                maximum,
                len(tokenizer.convert_tokens_to_string([token]).encode("utf-8")),
            )
        except Exception:
            continue
    return maximum or None


def load_longbench_samples(args, tokenizer=None) -> list[Sample]:
    revision = args.dataset_revision or LONGBENCH_REVISION
    rows = _load_hf_rows(LONGBENCH_DATASET, "train", revision)
    if args.sample_id:
        wanted = set(args.sample_id)
        rows = [row for row in rows if str(row["_id"]) in wanted]
    rows = stable_sample_order(rows, "_id", args.seed)
    if args.limit is not None and not args.sample_id:
        length_rank = {"short": 0, "medium": 1, "long": 2}
        rows.sort(key=lambda row: length_rank.get(str(row.get("length")).lower(), 3))
    builder = _longbench_question_first if args.prompt_order == "question-first" else _longbench_question_last
    max_token_bytes = _max_decoded_token_bytes(tokenizer) if tokenizer else None
    input_token_limit = args.max_model_len - args.max_new_tokens
    samples = []
    for row in rows:
        prompt = builder(row)
        metadata = {
            key: row.get(key)
            for key in ("domain", "sub_domain", "difficulty", "length")
        }
        prompt_bytes = len(prompt.encode("utf-8"))
        maximum_representable_bytes = (
            input_token_limit * max_token_bytes if max_token_bytes else None
        )
        if (
            maximum_representable_bytes is not None
            and prompt_bytes > maximum_representable_bytes
        ):
            metadata["preparation_exclusion"] = {
                "type": "context_length_preflight",
                "prompt_utf8_bytes": prompt_bytes,
                "input_token_limit": input_token_limit,
                "max_decoded_token_bytes": max_token_bytes,
                "message": (
                    "prompt cannot fit the exact input budget even if every token "
                    f"decoded to {max_token_bytes} UTF-8 bytes; tokenization was "
                    "skipped and exact token counts were not computed"
                ),
            }
        samples.append(Sample(
            dataset="longbench-v2",
            dataset_revision=revision,
            sample_id=str(row["_id"]),
            prompt=prompt,
            prompt_variant=args.prompt_order,
            reference_answer=str(row["answer"]).strip().upper(),
            metadata=metadata,
        ))
    return samples


def extract_choice_letter(response: str) -> Score:
    text = response.strip().replace("*", "")
    candidates: list[str] = []
    boxed = re.findall(r"\\(?:boxed|fbox)\s*\{\s*\(?([A-D])\)?\s*\}", text, re.I)
    explicit_clauses = re.findall(
        r"(?:the\s+)?(?:correct\s+answer|final\s+answer|answer)\s*"
        r"(?:is|:)?\s*([^\.\n]+)", text, re.I,
    )
    explicit = [
        letter
        for clause in explicit_clauses
        for letter in re.findall(r"\b([A-D])\b", clause, re.I)
    ]
    candidates.extend(boxed)
    candidates.extend(explicit)
    if re.fullmatch(r"\(?([A-D])\)?[.\s]*", text, re.I):
        candidates.append(text.strip()[0 if text[0].isalnum() else 1].upper())
    letters = {letter.upper() for letter in candidates}
    if len(letters) == 1:
        return Score(letters.pop(), None)
    if len(letters) > 1:
        return Score(None, None, "ambiguous answer: multiple distinct letters were present")
    return Score(None, None, "no unambiguous A/B/C/D answer found")


def score_choice(response: str, reference: str) -> Score:
    parsed = extract_choice_letter(response)
    if parsed.extracted_answer is None:
        return parsed
    return Score(parsed.extracted_answer, parsed.extracted_answer == reference,
                 parsed.parse_error)


def load_math_samples(args) -> list[Sample]:
    revision = args.dataset_revision or MATH_REVISION
    rows = _load_hf_rows(MATH_DATASET, "test", revision)
    if args.sample_id:
        wanted = set(args.sample_id)
        rows = [row for row in rows if str(row["unique_id"]) in wanted]
    rows = stable_sample_order(rows, "unique_id", args.seed)
    return [
        Sample(
            dataset="math-500",
            dataset_revision=revision,
            sample_id=str(row["unique_id"]),
            prompt=(
                f"{row['problem']}\n\n"
                "Please reason step by step, and put your final answer within \\boxed{}."
            ),
            prompt_variant="math-reasoning",
            reference_answer=str(row["answer"]),
            metadata={
                "subject": row.get("subject"),
                "level": row.get("level"),
                "canonical_solution_present": bool(row.get("solution")),
            },
        )
        for row in rows
    ]


def extract_last_boxed(response: str) -> str | None:
    starts = [match.start() for match in re.finditer(r"\\(?:boxed|fbox)\s*", response)]
    if not starts:
        return None
    start = starts[-1]
    opening = response.find("{", start)
    if opening < 0:
        match = re.match(r"\\(?:boxed|fbox)\s+([^\s$]+)", response[start:])
        return match.group(1).strip() if match else None
    depth = 0
    for index in range(opening, len(response)):
        if response[index] == "{":
            depth += 1
        elif response[index] == "}":
            depth -= 1
            if depth == 0:
                return response[opening + 1:index].strip()
    return None


def _split_math_tuple(value: str) -> list[str] | None:
    stripped = value.strip().replace("\\left", "").replace("\\right", "")
    pairs = (("(", ")"), ("[", "]"), ("\\{", "\\}"))
    for left, right in pairs:
        if stripped.startswith(left) and stripped.endswith(right):
            stripped = stripped[len(left):-len(right)].strip()
            break
    else:
        return None
    pieces: list[str] = []
    depth = 0
    start = 0
    for index, char in enumerate(stripped):
        if char in "{[(":
            depth += 1
        elif char in "}])":
            depth -= 1
        elif char == "," and depth == 0:
            pieces.append(stripped[start:index].strip())
            start = index + 1
    if not pieces:
        return None
    pieces.append(stripped[start:].strip())
    return pieces


def math_equivalent(prediction: str, reference: str) -> bool:
    from math_verify import parse, verify
    from latex2sympy2_extended import latex2sympy
    from sympy import simplify

    prediction_parsed = parse(prediction)
    reference_parsed = parse(reference)
    if prediction_parsed and reference_parsed and verify(reference_parsed, prediction_parsed):
        return True
    predicted_parts = _split_math_tuple(prediction)
    reference_parts = _split_math_tuple(reference)
    if predicted_parts and reference_parts and len(predicted_parts) == len(reference_parts):
        return all(math_equivalent(left, right)
                   for left, right in zip(predicted_parts, reference_parts))
    try:
        predicted_expr = latex2sympy(prediction)
        reference_expr = latex2sympy(reference)
        difference = simplify(predicted_expr - reference_expr)
        if difference == 0:
            return True
    except Exception:
        pass
    if not prediction_parsed or not reference_parsed:
        raise ValueError("mathematical parsers could not parse one or both answers")
    return False


def score_math(response: str, reference: str) -> Score:
    extracted = extract_last_boxed(response)
    if extracted is None:
        return Score(None, None, "no complete \\boxed{} answer found")
    try:
        return Score(extracted, math_equivalent(extracted, reference))
    except ValueError as error:
        return Score(extracted, None, f"math parse failure: {error}")


def shuffle_gpqa_answers(row: dict[str, Any], seed: int) -> tuple[list[str], str]:
    sample_id = str(row.get("Record ID") or row.get("record_id") or row.get("id"))
    answers = [
        str(row["Correct Answer"]),
        str(row["Incorrect Answer 1"]),
        str(row["Incorrect Answer 2"]),
        str(row["Incorrect Answer 3"]),
    ]
    shuffled = shuffle_stable(answers, sample_id, seed)
    return shuffled, CHOICES[shuffled.index(answers[0])]


def _gpqa_prompt(row: dict[str, Any], answers: list[str]) -> str:
    return (
        f"{row['Question']}\n\n"
        + "\n".join(f"({letter}) {answer}" for letter, answer in zip(CHOICES, answers))
        + "\n\nAnswer with exactly one of A, B, C, or D."
    )


def load_gpqa_samples(args) -> list[Sample]:
    revision = args.dataset_revision or GPQA_REVISION
    try:
        rows = _load_hf_rows(GPQA_DATASET, "train", revision, "gpqa_diamond")
    except Exception as error:
        raise RuntimeError(
            "GPQA Diamond is a gated official dataset and could not be loaded. "
            "Authenticate with Hugging Face access to Idavidrein/gpqa, then rerun; "
            f"no substitute dataset was used. ({type(error).__name__}: {error})"
        ) from error
    id_key = "Record ID" if rows and "Record ID" in rows[0] else "record_id"
    if args.sample_id:
        wanted = set(args.sample_id)
        rows = [row for row in rows if str(row.get(id_key, row.get("id"))) in wanted]
    rows = stable_sample_order(rows, id_key, args.seed)
    samples = []
    for row in rows:
        sample_id = str(row[id_key])
        answers, correct_letter = shuffle_gpqa_answers(row, args.seed)
        samples.append(Sample(
            dataset="gpqa-diamond",
            dataset_revision=revision,
            sample_id=sample_id,
            prompt=_gpqa_prompt(row, answers),
            prompt_variant="gpqa-shuffled-4-choice",
            reference_answer=correct_letter,
            metadata={
                "correct_letter": correct_letter,
                "choice_text_sha256": __import__("hashlib").sha256(
                    "\0".join(answers).encode()).hexdigest(),
            },
        ))
    return samples


def _filler_token_ids(tokenizer, count: int) -> list[int]:
    sentence = (
        "The record describes routine inventory movements and ordinary observations. "
    )
    sentence_ids = tokenizer.encode(sentence, add_special_tokens=False)
    return (sentence_ids * ((count + len(sentence_ids) - 1) // len(sentence_ids)))[:count]


def _make_niah_context(tokenizer, target_tokens: int, depth: int,
                      name: str, thing: str, code: str) -> tuple[str, str]:
    fact = f"The storage code for the {name} {thing} is {code}."
    fact_ids = tokenizer.encode(fact, add_special_tokens=False)
    filler_count = max(target_tokens - len(fact_ids), 1)
    filler_ids = _filler_token_ids(tokenizer, filler_count)
    insertion = round(depth / 100 * len(filler_ids))
    context_ids = filler_ids[:insertion] + fact_ids + filler_ids[insertion:]
    context = tokenizer.decode(context_ids, skip_special_tokens=True)
    actual = len(tokenizer.encode(context, add_special_tokens=False))
    if actual < target_tokens:
        context += " x" * (target_tokens - actual)
        actual = len(tokenizer.encode(context, add_special_tokens=False))
    while actual < target_tokens:
        context += " x"
        actual = len(tokenizer.encode(context, add_special_tokens=False))
    if actual != target_tokens:
        raise RuntimeError(
            f"could not generate exact NIAH context length: wanted {target_tokens}, got {actual}"
        )
    if fact not in context:
        raise RuntimeError("planted fact was not preserved in generated context")
    return context, fact


def load_niah_samples(args, tokenizer) -> list[Sample]:
    revision = "custom-deterministic-v1"
    pairs = []
    names = ("Halvorsen", "Okonkwo", "Varga", "Thistlewood", "Marchetti")
    things = ("archive", "greenhouse", "observatory", "boathouse", "foundry")
    for index, depth in enumerate(args.niah_depths):
        rng = random.Random(f"{args.seed}:niah:{depth}:{args.context_tokens}:{index}")
        name = names[index % len(names)]
        thing = things[index % len(things)]
        code = str(rng.randrange(1000, 10000))
        context, fact = _make_niah_context(
            tokenizer, args.context_tokens, depth, name, thing, code,
        )
        sample_id = f"niah-{args.seed}-{args.context_tokens}-{depth}"
        if args.prompt_order == "question-first":
            prompt = (
                "Find the four-digit storage code for the named object in the complete context.\n"
                f"Object: the {name} {thing}. Return only its four-digit code.\n\n"
                f"<context>\n{context}\n</context>"
            )
        else:
            prompt = (
                f"<context>\n{context}\n</context>\n\n"
                "A synthetic access fact was inserted into this context. "
                f"Return only the four-digit storage code for the {name} {thing}."
            )
        pairs.append(Sample(
            dataset="custom-planted-fact-niah",
            dataset_revision=revision,
            sample_id=sample_id,
            prompt=prompt,
            prompt_variant=args.prompt_order,
            reference_answer=code,
            metadata={
                "workload_label": "custom deterministic planted-fact NIAH",
                "target_context_tokens": args.context_tokens,
                "actual_context_tokens": len(tokenizer.encode(
                    context, add_special_tokens=False)),
                "needle_depth_percent": depth,
                "needle_fact": fact,
            },
        ))
    if args.sample_id:
        wanted = set(args.sample_id)
        pairs = [sample for sample in pairs if sample.sample_id in wanted]
    return pairs


def score_niah(response: str, reference: str) -> Score:
    codes = re.findall(r"(?<!\d)(\d{4})(?!\d)", response)
    if len(set(codes)) == 1:
        return Score(codes[0], codes[0] == reference)
    if len(codes) > 1:
        return Score(None, None, "ambiguous response: multiple distinct four-digit codes")
    return Score(None, None, "no four-digit retrieval code found")


# The combined sweep's task files (VaSE's data/{task}/test.jsonl, which scissorhands-kv also reads),
# so all three harnesses answer the same questions. Prompts follow VaSE's eval_hf.py: the question as
# written, plus its step-by-step \boxed{} line on the math tasks (the multiple-choice files already say
# to box the letter). Rows keep file order, so --limit N takes the same first N questions as VaSE.
SHARED_MATH_TASKS = {"math", "gsm8k", "aime24", "aime25", "aime26", "hmmt"}
SHARED_CHOICE_TASKS = {"gpqa", "longbench_v2", "planted"}
SHARED_PREFIX = "shared/"
SHARED_MATH_SUFFIX = "\nPlease reason step by step, and put your final answer within \\boxed{}."


def load_shared_samples(args) -> list[Sample]:
    import hashlib
    import json

    task = args.task_name
    if task not in SHARED_MATH_TASKS | SHARED_CHOICE_TASKS:
        raise ValueError(f"no shared-task scorer for {task!r}")
    with open(args.task_file, "rb") as task_file:
        raw = task_file.read()
    # "\n" only: splitlines() would also break at Unicode line separators inside the text
    rows = [json.loads(line) for line in raw.decode("utf-8").split("\n") if line.strip()]
    rows = sorted(({"idx": i, **row} if "idx" not in row else row for i, row in enumerate(rows)),
                  key=lambda row: row["idx"])
    if args.sample_id:
        wanted = set(args.sample_id)
        rows = [row for row in rows if str(row["idx"]) in wanted]
    revision = "sha256:" + hashlib.sha256(raw).hexdigest()
    samples = []
    for row in rows:
        question = next((str(row[key]) for key in ("question", "problem", "Question", "input", "prompt")
                         if key in row), "").strip()
        reference = str(row["answer"]).strip()
        samples.append(Sample(
            dataset=SHARED_PREFIX + task,
            dataset_revision=revision,
            sample_id=str(row["idx"]),
            prompt=question + (SHARED_MATH_SUFFIX if task in SHARED_MATH_TASKS else ""),
            prompt_variant="vase-eval-hf",
            reference_answer=reference.upper() if task in SHARED_CHOICE_TASKS else reference,
            metadata={key: row[key] for key in ("id", "unique_id", "subject", "level", "domain",
                                                "difficulty", "length", "truncated") if key in row},
        ))
    return samples


def load_samples(name: str, args, tokenizer) -> list[Sample]:
    if name == "shared":
        return load_shared_samples(args)
    if name == "longbench-v2":
        return load_longbench_samples(args, tokenizer)
    if name == "math-500":
        return load_math_samples(args)
    if name == "gpqa-diamond":
        return load_gpqa_samples(args)
    if name == "niah":
        return load_niah_samples(args, tokenizer)
    raise ValueError(f"unknown dataset {name!r}")


def score_response(dataset: str, response: str, reference: str) -> Score:
    if dataset.startswith(SHARED_PREFIX):
        task = dataset[len(SHARED_PREFIX):]
        if task in SHARED_CHOICE_TASKS:
            return score_choice(response, reference)
        if task in SHARED_MATH_TASKS:
            return score_math(response, reference)
    if dataset == "longbench-v2" or dataset == "gpqa-diamond":
        return score_choice(response, reference)
    if dataset == "math-500":
        return score_math(response, reference)
    if dataset == "custom-planted-fact-niah":
        return score_niah(response, reference)
    raise ValueError(f"no scorer for dataset {dataset!r}")
