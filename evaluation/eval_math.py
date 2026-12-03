#!/usr/bin/env python3
"""
Evaluate model predictions on MATH against `math_test.jsonl`.
Prioritizes official verifiers:
  - `math_verify` (default): Hugging Face official symbolic & LaTeX verifier
  - `hendrycks`: Original Hendrycks MATH official `math_equivalence.is_equiv`
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Optional, Tuple


# ---------------------------------------------------------------------------
# 1. Official Hendrycks MATH boxed extraction + math_equivalence.is_equiv
# ---------------------------------------------------------------------------

def last_boxed_only_string(string: str) -> Optional[str]:
    """Official Hendrycks boxed extractor (supports \\boxed and \\fbox)."""
    idx = string.rfind("\\boxed")
    if "\\boxed " in string:
        return "\\boxed " + string.split("\\boxed ")[-1].split("$")[0]
    if idx < 0:
        idx = string.rfind("\\fbox")
        if idx < 0:
            return None

    i = idx
    right_brace_idx = None
    num_left_braces_open = 0
    while i < len(string):
        if string[i] == "{":
            num_left_braces_open += 1
        if string[i] == "}":
            num_left_braces_open -= 1
            if num_left_braces_open == 0:
                right_brace_idx = i
                break
        i += 1

    return None if right_brace_idx is None else string[idx : right_brace_idx + 1]


def remove_boxed(s: Optional[str]) -> Optional[str]:
    """Strip \\boxed{...} or \\fbox{...} wrapper safely."""
    if s is None:
        return None
    if s.startswith("\\boxed "):
        return s[len("\\boxed ") :]
    for prefix in ("\\boxed{", "\\fbox{"):
        if s.startswith(prefix) and s.endswith("}"):
            return s[len(prefix) : -1]
    return s


def grade_with_hendrycks(pred_text: str, gold_answer: str) -> Tuple[bool, Optional[str]]:
    try:
        from math_equivalence import is_equiv
    except ImportError as e:
        raise ImportError(
            "Hendrycks official grader not installed. Run:\n"
            "  pip install git+https://github.com/hendrycks/math.git"
        ) from e

    boxed = last_boxed_only_string(pred_text)
    extracted = remove_boxed(boxed) if boxed is not None else pred_text.strip()
    correct = bool(is_equiv(extracted, gold_answer))
    return correct, extracted


# ---------------------------------------------------------------------------
# 2. Official Hugging Face `math-verify` symbolic grader (recommended)
# ---------------------------------------------------------------------------
import re


def _unwrap_macro(s: str, macro: str) -> str:
    """Safely strip a single outer \\text{...} or \\mathrm{...} wrapper if braces match."""
    prefix = f"\\{macro}{{"
    if not (s.startswith(prefix) and s.endswith("}")):
        return s
    depth = 0
    for i, ch in enumerate(s[len(prefix) - 1 :], start=len(prefix) - 1):
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return s[len(prefix) : -1].strip() if i == len(s) - 1 else s
    return s


def normalize_simple(s: str) -> str:
    """Conservative normalization for exact-match fallback (e.g. text/base answers)."""
    s = s.strip()
    if len(s) >= 2 and s[0] == "$" and s[-1] == "$":
        s = s[1:-1].strip()
    for macro in ("text", "mathrm", "textbf"):
        s = _unwrap_macro(s, macro)
    return " ".join(s.split())


def _looks_like_bare_math(s: str) -> bool:
    if not s or "\n" in s or len(s) > 200:
        return False
    return ("\\" in s) or (re.search(r"[A-Za-z]{2,}", s) is None)


def build_math_verify_grader():
    try:
        from math_verify import ExprExtractionConfig, LatexExtractionConfig, parse, verify
    except ImportError as e:
        raise ImportError(
            "Hugging Face official math-verify not installed. Run:\n"
            '  pip install "math-verify[antlr4_13_2]"'
        ) from e

    gold_cfg = [LatexExtractionConfig(), ExprExtractionConfig()]
    pred_cfg = [
        LatexExtractionConfig(boxed_match_priority=0),
        ExprExtractionConfig(),
    ]

    def _safe_verify(gold_parsed, pred_parsed) -> bool:
        if not gold_parsed or not pred_parsed:
            return False
        try:
            return bool(verify(gold_parsed, pred_parsed))
        except Exception:
            return False

    def _grade(pred_text: str, gold_answer: str) -> Tuple[bool, str]:
        gold_norm = normalize_simple(gold_answer)

        # 1. If model output contains \boxed{...}, extract it first
        boxed_str = last_boxed_only_string(pred_text)
        boxed_content = remove_boxed(boxed_str) if boxed_str is not None else None

        if boxed_content is not None:
            if normalize_simple(boxed_content) == gold_norm:
                return True, boxed_content
            gold_parsed = parse(f"\\boxed{{{gold_answer}}}", extraction_config=gold_cfg)
            pred_parsed = parse(f"\\boxed{{{boxed_content}}}", extraction_config=gold_cfg)
            return _safe_verify(gold_parsed, pred_parsed), str(pred_parsed)

        # 2. No \boxed{...}: check exact match for bare answers (also handles pure text gold)
        stripped = pred_text.strip()
        if normalize_simple(stripped) == gold_norm:
            return True, stripped

        gold_parsed = parse(f"\\boxed{{{gold_answer}}}", extraction_config=gold_cfg)
        if not gold_parsed:
            return False, "[]"

        # 3. For bare LaTeX/math without delimiters (e.g. "\frac{2}{4}"), wrap before ExprExtractionConfig
        has_latex_env = any(tok in stripped for tok in ("$", "\\(", "\\[", "\\boxed"))
        if not has_latex_env and _looks_like_bare_math(stripped):
            wrapped_parsed = parse(f"\\boxed{{{stripped}}}", extraction_config=gold_cfg)
            if _safe_verify(gold_parsed, wrapped_parsed):
                return True, str(wrapped_parsed)

        # 4. General CoT fallback
        pred_parsed = parse(pred_text, extraction_config=pred_cfg)
        return _safe_verify(gold_parsed, pred_parsed), str(pred_parsed)

    return _grade


# ---------------------------------------------------------------------------
# IO helpers
# ---------------------------------------------------------------------------

def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def extract_gold_answer(row: dict[str, Any]) -> str:
    if "messages" in row:
        for msg in reversed(row["messages"]):
            if msg.get("role") == "assistant":
                return str(msg["content"]).strip()
    for key in ("answer", "gold", "label", "target"):
        if key in row and row[key] is not None:
            return str(row[key]).strip()
    raise KeyError(f"Cannot find gold answer field in row keys: {list(row.keys())}")


def extract_prediction(row: dict[str, Any], pred_key: Optional[str] = None) -> str:
    if pred_key:
        return str(row[pred_key])
    for key in ("prediction", "predict", "response", "output", "generated_text"):
        if key in row and row[key] is not None:
            return str(row[key])
    if "messages" in row:
        for msg in reversed(row["messages"]):
            if msg.get("role") == "assistant":
                return str(msg["content"])
    raise KeyError(
        f"Cannot auto-detect prediction field in keys {list(row.keys())}. "
        "Pass --pred-key explicitly."
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Official MATH benchmark evaluation")
    parser.add_argument(
        "--gold-file",
        type=str,
        required=True,
        help="Path to math_test.jsonl (contains ground-truth answers)",
    )
    parser.add_argument(
        "--pred-file",
        type=str,
        required=True,
        help="Path to predictions JSONL (aligned line-by-line with gold-file)",
    )
    parser.add_argument(
        "--meta-file",
        type=str,
        default=None,
        help="Optional math_test_meta.jsonl for per-subject and per-level breakdown",
    )
    parser.add_argument(
        "--pred-key",
        type=str,
        default=None,
        help="Field name for model prediction in pred-file (auto-detected if omitted)",
    )
    parser.add_argument(
        "--grader",
        type=str,
        choices=["math_verify", "hendrycks"],
        default="math_verify",
        help="Official grader backend (default: math_verify)",
    )
    parser.add_argument(
        "--save-details",
        type=str,
        default="eval_details.jsonl",
        help="Path to save per-sample grading results",
    )
    args = parser.parse_args()

    gold_rows = load_jsonl(Path(args.gold_file))
    pred_rows = load_jsonl(Path(args.pred_file))
    assert len(gold_rows) == len(pred_rows), (
        f"Line count mismatch: gold={len(gold_rows)}, pred={len(pred_rows)}"
    )

    meta_rows = load_jsonl(Path(args.meta_file)) if args.meta_file else None
    if meta_rows is not None:
        assert len(meta_rows) == len(gold_rows), "meta-file line count mismatch"

    grader_fn = (
        build_math_verify_grader()
        if args.grader == "math_verify"
        else grade_with_hendrycks
    )

    total = len(gold_rows)
    correct_cnt = 0
    by_subject = defaultdict(lambda: [0, 0])
    by_level = defaultdict(lambda: [0, 0])
    details = []

    for idx, (g_row, p_row) in enumerate(zip(gold_rows, pred_rows)):
        gold_ans = extract_gold_answer(g_row)
        pred_text = extract_prediction(p_row, args.pred_key)
        is_correct, parsed_pred = grader_fn(pred_text, gold_ans)

        if is_correct:
            correct_cnt += 1

        meta = meta_rows[idx] if meta_rows else {}
        subject = meta.get("subject", "Unknown")
        level = meta.get("level", -1)

        by_subject[subject][1] += 1
        by_level[level][1] += 1
        if is_correct:
            by_subject[subject][0] += 1
            by_level[level][0] += 1

        details.append(
            {
                "index": idx,
                "unique_id": meta.get("unique_id", str(idx)),
                "subject": subject,
                "level": level,
                "gold": gold_ans,
                "parsed_pred": parsed_pred,
                "correct": is_correct,
                "raw_pred": pred_text,
            }
        )

    # Save detailed results
    detail_path = Path(args.save_details)
    with detail_path.open("w", encoding="utf-8") as f:
        for d in details:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")

    # Print summary
    acc = 100.0 * correct_cnt / total if total else 0.0
    print("=" * 60)
    print(f"Grader  : {args.grader}")
    print(f"Overall : {correct_cnt} / {total} ({acc:.2f}%)")
    print("=" * 60)

    if meta_rows is not None:
        print("\nBy Level:")
        for lvl in sorted(by_level.keys()):
            c, n = by_level[lvl]
            print(f"  Level {lvl:<2}: {c:3d} / {n:3d} ({100.0 * c / n:6.2f}%)")

        print("\nBy Subject:")
        for subj in sorted(by_subject.keys()):
            c, n = by_subject[subj]
            print(f"  {subj:<25}: {c:3d} / {n:3d} ({100.0 * c / n:6.2f}%)")

    print(f"\nDetailed results saved to -> {detail_path}")


if __name__ == "__main__":
    main()
