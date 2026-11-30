"""Select reproducible held-out deepfake-detection test cases from saved predictions.

The script is intentionally CSV-first: the saved recording-level predictions are
the authoritative source for published outcomes.  It never refits a model or
changes a decision threshold.
"""
from __future__ import annotations

import argparse
import ast
import csv
import json
import math
import itertools
from collections import Counter, defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_PREDICTIONS = Path(r"D:\chrome downloads\Original_Proposed_Model_Predictions.csv")
DEFAULT_CONFIG = Path(r"D:\Thesissss\code\config.py")
DEFAULT_OUTPUT = PROJECT_ROOT / "test_case_analysis"

REQUIRED_COLUMNS = {
    "split", "clip_id", "speaker", "condition", "true_label", "probability",
    "threshold", "predicted_label", "actual_class", "predicted_class", "outcome",
}
OUTCOMES = {"TP", "TN", "FP", "FN"}


def read_predictions(path: Path) -> list[dict]:
    with path.open("r", newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    if not rows or not REQUIRED_COLUMNS.issubset(rows[0]):
        missing = REQUIRED_COLUMNS - (set(rows[0]) if rows else set())
        raise ValueError(f"Prediction CSV is missing required columns: {sorted(missing)}")
    for row in rows:
        row["true_label"] = int(row["true_label"])
        row["predicted_label"] = int(row["predicted_label"])
        row["probability"] = float(row["probability"])
        row["threshold"] = float(row["threshold"])
        if not 0.0 <= row["probability"] <= 1.0 or not math.isfinite(row["probability"]):
            raise ValueError(f"Invalid probability for {row['clip_id']!r}")
        if row["outcome"] not in OUTCOMES:
            raise ValueError(f"Invalid outcome for {row['clip_id']!r}: {row['outcome']!r}")
    return rows


def expected_outcome(label: int, prediction: int) -> str:
    return {(1, 1): "TP", (0, 0): "TN", (0, 1): "FP", (1, 0): "FN"}[(label, prediction)]


def validate_predictions(rows: list[dict]) -> float:
    thresholds = {row["threshold"] for row in rows}
    if len(thresholds) != 1:
        raise ValueError(f"Expected one locked threshold; found {sorted(thresholds)}")
    threshold = thresholds.pop()
    seen = set()
    for row in rows:
        key = (row["split"], row["clip_id"])
        if key in seen:
            raise ValueError(f"Duplicate recording identity: {key}")
        seen.add(key)
        prediction = int(row["probability"] >= threshold)  # Equality is AI by design.
        if prediction != row["predicted_label"]:
            raise ValueError(f"Saved prediction mismatch for {row['clip_id']}")
        if expected_outcome(row["true_label"], prediction) != row["outcome"]:
            raise ValueError(f"Outcome mismatch for {row['clip_id']}")
    return threshold


def development_speakers(config_path: Path | None) -> set[str]:
    """Read FOLD_ASSIGNMENTS without executing the external configuration file."""
    if not config_path or not config_path.is_file():
        return set()
    tree = ast.parse(config_path.read_text(encoding="utf-8"), filename=str(config_path))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "FOLD_ASSIGNMENTS"
            for target in node.targets
        ):
            return set(ast.literal_eval(node.value))
    return set()


def margin(row: dict, threshold: float) -> float:
    return row["probability"] - threshold if row["true_label"] else threshold - row["probability"]


def pick(rows: list[dict], outcome: str, key, reverse: bool = False) -> dict | None:
    eligible = [row for row in rows if row["outcome"] == outcome]
    if not eligible:
        return None
    # Negating only the primary numeric criterion preserves ascending clip-ID
    # tie-breaking even when selecting a maximum.
    return sorted(eligible, key=lambda row: ((-key(row) if reverse else key(row)), row["clip_id"]))[0]


def select_cases(rows: list[dict], threshold: float, group: str) -> list[dict]:
    """Apply the requested deterministic selection rules within one condition group."""
    correct = [row for row in rows if row["outcome"] in {"TP", "TN"}]
    selected: list[tuple[str, dict | None, str]] = [
        ("BEST_TRUE_POSITIVE", pick(rows, "TP", lambda row: row["probability"], reverse=True),
         "Highest final AI probability among correctly classified AI recordings."),
        ("BEST_TRUE_NEGATIVE", pick(rows, "TN", lambda row: row["probability"]),
         "Lowest final AI probability among correctly classified authentic recordings."),
        ("BORDERLINE_CORRECT", min(correct, key=lambda row: (abs(row["probability"] - threshold), row["clip_id"])) if correct else None,
         "Correct prediction with the smallest absolute distance from the locked threshold."),
        ("WORST_FALSE_POSITIVE", pick(rows, "FP", lambda row: row["probability"], reverse=True),
         "Authentic recording with the highest final AI probability."),
        ("WORST_FALSE_NEGATIVE", pick(rows, "FN", lambda row: row["probability"]),
         "AI recording with the lowest final AI probability."),
    ]
    if correct:
        median_margin = sorted(margin(row, threshold) for row in correct)[(len(correct) - 1) // 2]
        average = min(correct, key=lambda row: (abs(margin(row, threshold) - median_margin), row["clip_id"]))
        selected.insert(2, ("AVERAGE_CORRECT", average,
                            "Operational representative case: correct-classification margin closest to the lower median margin."))
    else:
        selected.insert(2, ("AVERAGE_CORRECT", None, "Unavailable: no correctly classified recordings."))

    cases = []
    for ordinal, (kind, row, rule) in enumerate(selected, start=1):
        case_id = f"{group}-{ordinal:02d}-{kind}"
        if row is None:
            cases.append({"case_id": case_id, "group": group, "kind": kind, "available": False, "rule": rule})
            continue
        cases.append({
            "case_id": case_id, "group": group, "kind": kind, "available": True,
            "rule": rule, "clip_id": row["clip_id"], "split": row["split"], "speaker": row["speaker"],
            "condition": row["condition"], "true_label": row["true_label"], "probability": row["probability"],
            "threshold": threshold, "predicted_label": row["predicted_label"], "outcome": row["outcome"],
            "margin": margin(row, threshold),
        })
    return cases


def paper_row(case: dict) -> dict:
    if not case["available"]:
        return {"Test Case": case["case_id"], "Result": "Unavailable", "Remarks": case["rule"]}
    actual = "AI-generated" if case["true_label"] else "Authentic"
    predicted = "AI-generated" if case["predicted_label"] else "Authentic"
    result = f"{case['clip_id']} | Actual: {actual}; Predicted: {predicted}; AI probability: {case['probability']:.6f}; {case['outcome']}"
    remarks = f"Condition: {case['condition']}. {case['rule']} Architecture-stage attribution requires the intermediate held-out trace."
    return {"Test Case": f"{case['case_id']} — {case['clip_id']}", "Result": result, "Remarks": remarks}


def condition_summary(rows: list[dict], threshold: float) -> list[dict]:
    output = []
    ordered = sorted(rows, key=lambda row: (row["split"], row["condition"], row["clip_id"]))
    for (split, condition), group in itertools.groupby(
        ordered, key=lambda row: (row["split"], row["condition"])
    ):
        counts = Counter(row["outcome"] for row in group)
        n = sum(counts.values())
        output.append({"split": split, "condition": condition, "n_recordings": n, "tn": counts["TN"], "fp": counts["FP"], "fn": counts["FN"], "tp": counts["TP"], "error_count": counts["FP"] + counts["FN"], "error_rate": (counts["FP"] + counts["FN"]) / n if n else None, "threshold": threshold})
    return output


def write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, default=DEFAULT_PREDICTIONS)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    rows = read_predictions(args.predictions)
    threshold = validate_predictions(rows)
    dev_speakers = development_speakers(args.config)
    overlap = sorted({row["speaker"] for row in rows} & dev_speakers)
    if overlap:
        raise ValueError(f"Held-out speakers overlap development speakers: {overlap}")

    groups = [("CLEAN", [row for row in rows if row["split"] == "test"]),
              ("DEGRADED_POOLED", [row for row in rows if row["split"] == "test_degraded"])]
    for condition in sorted({row["condition"] for row in rows if row["split"] == "test_degraded"}):
        groups.append((f"DEGRADED_{condition.upper()}", [row for row in rows if row["split"] == "test_degraded" and row["condition"] == condition]))
    cases = [case for name, members in groups for case in select_cases(members, threshold, name)]

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_dir / "test_case_results.csv", [paper_row(case) for case in cases], ["Test Case", "Result", "Remarks"])
    write_csv(args.output_dir / "error_summary_by_condition.csv", condition_summary(rows, threshold), ["split", "condition", "n_recordings", "tn", "fp", "fn", "tp", "error_count", "error_rate", "threshold"])
    (args.output_dir / "selected_cases.json").write_text(json.dumps(cases, indent=2), encoding="utf-8")
    rules = {"prediction_source": str(args.predictions), "threshold": threshold, "threshold_rule": "AI when probability >= locked threshold; equality is AI.", "tie_breaking": "Ascending clip_id after the primary selection criterion.", "average_case": "Correct case whose signed correct-classification margin is closest to the lower median of correct margins.", "excluded_from_cache": ["combined_reference_AI.npz", "NOT_RECORDED_AI.npz"], "development_speaker_overlap": overlap, "n_predictions": len(rows)}
    (args.output_dir / "test_case_selection_rules.json").write_text(json.dumps(rules, indent=2), encoding="utf-8")
    print(f"Saved {len(cases)} selected cases to {args.output_dir}")


if __name__ == "__main__":
    main()
