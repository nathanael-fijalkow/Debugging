#!/usr/bin/env python3
"""
General grader for ML debugging exercises.

Usage:
    python grader.py <exercise_dir> [submission_file]

Arguments:
    exercise_dir      Path to the exercise folder.
                      Must contain: exercise.py, solution.py, config.json
    submission_file   Path to the student's submission.
                      Defaults to <exercise_dir>/submission.py

The grader:
  1. Counts how many lines were changed from exercise.py to the submission,
     and checks it does not exceed the limit set in config.json.
  2. Runs baseline (exercise.py), the submission, and the reference solution,
     then reports the performance improvement ratio.

Each exercise script must print exactly one line of the form:
    METRIC: <float>
"""

import difflib
import json
import math
import os
import subprocess
import sys
from typing import Optional, Tuple


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_config(exercise_dir: str) -> dict:
    path = os.path.join(exercise_dir, "config.json")
    with open(path) as f:
        return json.load(f)


def count_changed_lines(original: str, modified: str) -> int:
    """Return the number of lines that differ between two files.

    Each replace / insert / delete block contributes max(removed, added) lines
    to the total, so a simple 1-for-1 substitution counts as 1 changed line.
    """
    with open(original) as f:
        lines_a = f.readlines()
    with open(modified) as f:
        lines_b = f.readlines()

    total = 0
    sm = difflib.SequenceMatcher(None, lines_a, lines_b)
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            continue
        total += max(i2 - i1, j2 - j1)
    return total


def run_script(script_path: str) -> Tuple[Optional[float], str, str]:
    """Run a Python script and return (metric_value, stdout, stderr).

    The script must emit a line starting with "METRIC:" followed by a float.
    Returns None for the metric if the script crashes or the line is missing.
    """
    abs_path = os.path.abspath(script_path)
    try:
        result = subprocess.run(
            [sys.executable, abs_path],
            capture_output=True,
            text=True,
            timeout=120,
            cwd=os.path.dirname(abs_path),
        )
    except subprocess.TimeoutExpired:
        return None, "", "Script timed out after 120 s"
    except Exception as exc:
        return None, "", str(exc)

    metric: Optional[float] = None
    for line in result.stdout.splitlines():
        if line.strip().upper().startswith("METRIC:"):
            try:
                metric = float(line.split(":", 1)[1].strip())
            except ValueError:
                pass

    return metric, result.stdout, result.stderr


def fmt_metric(value: Optional[float], label: str = "") -> str:
    """Human-readable representation of a metric value."""
    prefix = f"{label}: " if label else ""
    if value is None:
        return f"{prefix}N/A  (script crashed or no METRIC line)"
    if math.isnan(value):
        return f"{prefix}nan  (model diverged)"
    if math.isinf(value):
        return f"{prefix}inf  (model diverged)"
    return f"{prefix}{value:.6f}"


def sep(char: str = "=", width: int = 60) -> str:
    return char * width


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)

    exercise_dir = sys.argv[1]
    submission_path = (
        sys.argv[2]
        if len(sys.argv) > 2
        else os.path.join(exercise_dir, "submission.py")
    )

    exercise_path = os.path.join(exercise_dir, "exercise.py")
    solution_path = os.path.join(exercise_dir, "solution.py")
    config_path   = os.path.join(exercise_dir, "config.json")

    # Validate that required files exist
    required = {
        "exercise.py": exercise_path,
        "solution.py": solution_path,
        "config.json": config_path,
        "submission":  submission_path,
    }
    missing = [name for name, path in required.items() if not os.path.exists(path)]
    if missing:
        print("ERROR: the following required files were not found:")
        for name in missing:
            print(f"  {name}  ->  {required[name]}")
        sys.exit(1)

    config = load_config(exercise_dir)
    title  = config.get("title", "ML Debugging Exercise")

    print()
    print(sep())
    print(f"  {title}")
    print(sep())

    # ── 1. Line-change check ────────────────────────────────────────────────
    max_changes = config.get("max_line_changes", 3)
    n_changes   = count_changed_lines(exercise_path, submission_path)
    changes_ok  = n_changes <= max_changes

    print(f"\n[1] Line-change check")
    print(f"    Changed lines : {n_changes}  (max allowed: {max_changes})")
    print(f"    Result        : {'PASS' if changes_ok else 'FAIL -- too many changes'}")

    # ── 2. Run scripts ──────────────────────────────────────────────────────
    print(f"\n[2] Running scripts")

    print("    Baseline  (exercise.py) ... ", end="", flush=True)
    baseline_metric, _,         baseline_err = run_script(exercise_path)
    print(fmt_metric(baseline_metric))
    if baseline_err and baseline_metric is None:
        print(f"    stderr: {baseline_err.strip()[:300]}")

    print("    Submission              ... ", end="", flush=True)
    sub_metric,      sub_stdout, sub_err     = run_script(submission_path)
    print(fmt_metric(sub_metric))
    if sub_err and sub_metric is None:
        print(f"    stderr: {sub_err.strip()[:300]}")

    print("    Reference solution      ... ", end="", flush=True)
    sol_metric,      _,          _           = run_script(solution_path)
    print(fmt_metric(sol_metric))

    # ── 3. Performance summary ──────────────────────────────────────────────
    print(f"\n[3] Performance summary")
    lower_is_better = config.get("metric_direction", "lower_is_better") == "lower_is_better"

    baseline_valid = baseline_metric is not None and math.isfinite(baseline_metric)
    sub_valid      = sub_metric      is not None and math.isfinite(sub_metric)
    sol_valid      = sol_metric      is not None and math.isfinite(sol_metric)

    # Improvement over baseline
    metric_ok: bool
    if not sub_valid:
        print("    Submission metric is not finite -- model may have diverged.")
        metric_ok = False
    elif not baseline_valid:
        print("    Baseline was broken (NaN/inf); any finite result is an improvement.")
        metric_ok = True
    else:
        if lower_is_better:
            ratio = baseline_metric / sub_metric
        else:
            ratio = sub_metric / baseline_metric
        print(f"    Improvement over baseline : {ratio:.2f}x")
        metric_ok = ratio >= 1.0

    # Gap from reference solution
    if sub_valid and sol_valid:
        if lower_is_better:
            gap_pct = (sub_metric - sol_metric) / sol_metric * 100.0
        else:
            gap_pct = (sol_metric - sub_metric) / sol_metric * 100.0

        if gap_pct <= 0.0:
            print(
                f"    vs reference solution     : matches or beats it"
                f"  ({sub_metric:.6f} <= {sol_metric:.6f})"
            )
        else:
            direction = "above" if lower_is_better else "below"
            print(
                f"    vs reference solution     : +{gap_pct:.1f}% {direction}"
                f"  ({sub_metric:.6f} vs {sol_metric:.6f})"
            )

    # Optional hard threshold from config
    threshold = config.get("pass_metric_threshold")
    if threshold is not None and sub_valid:
        passes_threshold = (
            sub_metric <= threshold if lower_is_better else sub_metric >= threshold
        )
        dir_sym = "<=" if lower_is_better else ">="
        print(
            f"    Target threshold          : {dir_sym} {threshold}"
            f"  ->  {'PASS' if passes_threshold else 'FAIL'}"
        )
        metric_ok = metric_ok and passes_threshold

    # ── 4. Final verdict ────────────────────────────────────────────────────
    overall_pass = changes_ok and metric_ok

    print(f"\n[4] Final verdict")
    status = "PASS" if overall_pass else "FAIL"
    reasons = []
    if not changes_ok:
        reasons.append(f"too many line changes ({n_changes} > {max_changes})")
    if not metric_ok:
        reasons.append("performance target not met")

    suffix = f"  -- {'; '.join(reasons)}" if reasons else ""
    print(f"    {status}{suffix}")
    print()


if __name__ == "__main__":
    main()
