"""Grade MATH-500 answers.

The model is asked to put its final answer in \\boxed{}. Grading uses
Math-Verify (HuggingFace's checker, which compares answers as math: 1/2 equals
0.5 equals \\frac{1}{2}) when it is installed, and always also records a strict
string match after the standard MATH normalization, so the two can be compared.
"""

from __future__ import annotations

import re
from typing import Optional


def last_boxed(text: str) -> Optional[str]:
    """Contents of the last \\boxed{...} (or \\fbox{...}), braces matched, else None."""
    if not text:
        return None
    i = max(text.rfind("\\boxed"), text.rfind("\\fbox"))
    if i < 0:
        return None
    j = text.find("{", i)
    if j < 0:
        # \boxed 5  (no braces)
        m = re.match(r"\\boxed\s+([^\s$]+)", text[i:])
        return m.group(1) if m else None
    depth = 0
    for k in range(j, len(text)):
        if text[k] == "{":
            depth += 1
        elif text[k] == "}":
            depth -= 1
            if depth == 0:
                return text[j + 1:k]
    return None


def _fix_fracs(s: str) -> str:
    # \frac12 -> \frac{1}{2}, \frac1{2} -> \frac{1}{2}
    parts = s.split("\\frac")
    out = parts[0]
    for p in parts[1:]:
        out += "\\frac"
        if p.startswith("{") or len(p) < 2:
            out += p
            continue
        a, rest = p[0], p[1:]
        if rest.startswith("{"):
            out += "{" + a + "}" + rest
        else:
            out += "{" + a + "}{" + rest[0] + "}" + rest[1:]
    return out


def _fix_sqrt(s: str) -> str:
    # \sqrt3 -> \sqrt{3}
    return re.sub(r"\\sqrt(\w)", r"\\sqrt{\1}", s)


def _slash_frac(s: str) -> str:
    # 3/4 -> \frac{3}{4} when both sides are plain integers
    m = re.fullmatch(r"(-?\d+)/(\d+)", s)
    return f"\\frac{{{m.group(1)}}}{{{m.group(2)}}}" if m else s


def normalize(s: Optional[str]) -> str:
    """The usual MATH answer normalization (after Hendrycks et al.)."""
    if s is None:
        return ""
    s = s.strip().replace("\n", "").rstrip(".")
    s = s.replace("\\!", "").replace("\\\\", "\\")
    s = s.replace("tfrac", "frac").replace("dfrac", "frac")
    s = s.replace("\\left", "").replace("\\right", "")
    s = s.replace("^{\\circ}", "").replace("^\\circ", "")
    s = s.replace("\\$", "").replace("$", "")
    s = s.replace("\\%", "").replace("%", "")
    # drop a trailing unit like \text{ cm} or \mbox{ inches}
    s = re.sub(r"\\(text|mbox)\{\s[^}]*\}$", "", s)
    s = re.sub(r"\\(text|textbf|mathrm|mbox)\{([^}]*)\}", r"\2", s)
    s = s.replace("\\,", "").replace("\\;", "").replace("\\ ", "").replace("~", "")
    s = s.replace(" .", " 0.").replace("{.", "{0.")
    if s.startswith("."):
        s = "0" + s
    # "x = 5" -> "5" when the left side is a short variable name
    if s.count("=") == 1 and len(s.split("=")[0].strip()) <= 2:
        s = s.split("=")[1]
    s = _fix_sqrt(s)
    s = s.replace(" ", "")
    s = _fix_fracs(s)
    if s == "0.5":
        s = "\\frac{1}{2}"
    s = _slash_frac(s)
    return s


def _math_verify(gold: str, output: str) -> Optional[bool]:
    """True/False from Math-Verify, or None when it is not installed or fails."""
    try:
        from math_verify import parse, verify
    except Exception:
        return None
    try:
        g = parse("$" + gold + "$")
        a = parse(output)
        if not g or not a:
            return False if g else None
        return bool(verify(g, a))
    except Exception:
        return None


def grade(output: str, gold: str, use_math_verify: bool = True) -> dict:
    pred = last_boxed(output)
    exact = pred is not None and normalize(pred) == normalize(gold)
    mv = _math_verify(gold, output) if use_math_verify else None
    return {
        "pred": pred if pred is not None else "",
        "correct": int(mv if mv is not None else exact),
        "correct_exact": int(exact),
        "correct_mv": None if mv is None else int(mv),
        "grader": "math_verify" if mv is not None else "exact",
    }
