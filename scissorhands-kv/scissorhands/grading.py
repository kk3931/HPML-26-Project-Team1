"""Answer extraction and grading for the reasoning tasks (MATH-500, GSM8K, AIME, HMMT; GPQA by option letter).

The model is asked to put its final answer in \\boxed{}. Grading compares the last boxed answer with the
reference after the normalisation used by the MATH benchmark (Hendrycks et al., 2021: `is_equiv` and
`strip_string`), plus a numeric comparison so that "0.5", "\\frac{1}{2}" and "1/2" agree and "1,000" equals
"1000". No symbolic algebra: the comparison that matters here is each eviction config against the full
cache on the same questions, and any grader blind spot affects both the same way.
"""
from __future__ import annotations

import re
from fractions import Fraction
from typing import Optional


def last_boxed(text: str) -> Optional[str]:
    """Contents of the last \\boxed{...} (or \\fbox{...}), with nested braces; None if there isn't one."""
    if not text:
        return None
    start = max(text.rfind("\\boxed"), text.rfind("\\fbox"))
    if start < 0:
        return None
    i = text.find("{", start)
    if i < 0:
        # "\boxed 5" (no braces)
        m = re.match(r"\\boxed\s+([^\s$]+)", text[start:])
        return m.group(1) if m else None
    depth = 0
    for j in range(i, len(text)):
        if text[j] == "{":
            depth += 1
        elif text[j] == "}":
            depth -= 1
            if depth == 0:
                return text[i + 1:j]
    return None  # unbalanced: the answer was cut off


_NUM = re.compile(r"-?\d[\d,]*(?:\.\d+)?|-?\.\d+")


def last_number(text: str) -> Optional[str]:
    """The last number in the text (GSM8K fallback when the model didn't box its answer)."""
    nums = _NUM.findall(text or "")
    return nums[-1].replace(",", "") if nums else None


CHOICE_TASKS = ("gpqa",)  # multiple choice: the answer is a letter A-D


def choice_letter(text: Optional[str]) -> Optional[str]:
    """The option letter in a boxed answer such as "C", "(C)", "\\text{C}" or "C. 10^-4 eV"; None if none."""
    m = re.match(r"\W*(?:\\text(?:bf)?\{\s*)?\(?([A-Da-d])\b", (text or "").strip())
    return m.group(1).upper() if m else None


def extract_answer(text: str, task: str) -> Optional[str]:
    """The model's final answer: the last \\boxed{}, else (GSM8K only) "answer is X" or the last number.
    For a multiple-choice task, the option letter (from the box, else "answer is (X)")."""
    boxed = last_boxed(text)
    if task in CHOICE_TASKS:
        if boxed is not None:
            return choice_letter(boxed)
        m = re.findall(r"answer is[:\s]*\(?([A-D])\b", text or "")
        return m[-1] if m else None
    if boxed is not None:
        return boxed.strip()
    if task == "gsm8k":
        m = re.findall(r"answer is[:\s]*\$?(-?[\d,]*\.?\d+)", text or "", flags=re.I)
        return m[-1].replace(",", "") if m else last_number(text)
    return None


# ------------------------------------------------------------ MATH normalisation (Hendrycks strip_string)
def _fix_fracs(s: str) -> str:
    parts = s.split("\\frac")
    out = parts[0]
    for sub in parts[1:]:
        out += "\\frac"
        if sub and sub[0] == "{":
            out += sub
            continue
        if len(sub) < 2:
            return s
        a, b, rest = sub[0], sub[1], sub[2:]
        if b != "{":
            out += "{" + a + "}{" + b + "}" + rest
        else:
            out += "{" + a + "}" + b + rest
    return out


def _fix_a_slash_b(s: str) -> str:
    m = re.fullmatch(r"(-?\d+)/(\d+)", s)
    return f"\\frac{{{m.group(1)}}}{{{m.group(2)}}}" if m else s


def _fix_sqrt(s: str) -> str:
    return re.sub(r"\\sqrt(\w)", r"\\sqrt{\1}", s)


def strip_string(s: str) -> str:
    s = s.replace("\n", "").replace("\\!", "").replace("\\\\", "\\")
    s = s.replace("tfrac", "frac").replace("dfrac", "frac")
    s = s.replace("\\left", "").replace("\\right", "")
    s = s.replace("^{\\circ}", "").replace("^\\circ", "").replace("\\circ", "")
    s = s.replace("\\$", "").replace("$", "")
    s = re.sub(r"\\text\{\s*([^{}]*)\}", r"\1", s)
    s = re.sub(r"\\mbox\{\s*([^{}]*)\}", r"\1", s)
    s = s.replace("\\%", "").replace("%", "")
    # units and trailing words the reference leaves out, e.g. "5 \text{ cm}" -> "5"
    # (needs a space: "3i" is a number, not 3 of a unit)
    s = re.sub(r"^(-?[\d.,/]+)\s+(?:[a-zA-Z]+\s*)+(\^\d)?$", r"\1", s.strip())
    s = s.replace(" .", " 0.").replace("{.", "{0.")
    if s.startswith("."):
        s = "0" + s
    # "x = 5" / "k=5" -> "5" (one short variable on the left only)
    if s.count("=") == 1 and len(s.split("=")[0].strip()) <= 2:
        s = s.split("=")[1]
    s = _fix_sqrt(s)
    s = s.replace(" ", "")
    s = _fix_fracs(s)
    if s == "0.5":
        s = "\\frac{1}{2}"
    s = _fix_a_slash_b(s)
    s = s.rstrip(".")
    return s


def _to_number(s: str) -> Optional[Fraction]:
    """A plain number, fraction or \\frac{a}{b} as an exact Fraction; None otherwise."""
    s = s.replace(",", "").replace("{,}", "")
    try:
        return Fraction(s)
    except (ValueError, ZeroDivisionError):
        pass
    m = re.fullmatch(r"(-?)\\frac\{(-?[\d.]+)\}\{(-?[\d.]+)\}", s)
    if m:
        try:
            v = Fraction(m.group(2)) / Fraction(m.group(3))
            return -v if m.group(1) else v
        except (ValueError, ZeroDivisionError):
            return None
    return None


def is_equiv(pred: Optional[str], gold: str) -> bool:
    if pred is None:
        return False
    try:
        a, b = strip_string(pred), strip_string(gold)
    except Exception:  # a malformed answer is wrong, not a crash
        return pred.strip() == gold.strip()
    if a == b:
        return True
    na, nb = _to_number(a), _to_number(b)
    if na is not None and nb is not None:
        return abs(na - nb) <= Fraction(1, 10**6) * max(1, abs(nb))
    return False
