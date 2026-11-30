"""Create non-fabricated architecture-trace scaffolds for selected held-out cases.

The supplied published CSV contains final recording scores only. This script
records all available facts and leaves expert/calibration/reference/temporal
fields empty unless an independently saved window-level trace is supplied.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT = PROJECT_ROOT / "test_case_analysis"
DEFAULT_CACHE = Path(r"D:\Thesissss\features")


def load_prediction_map(path: Path) -> dict[tuple[str, str], dict]:
    with path.open("r", newline="", encoding="utf-8-sig") as stream:
        return {(row["split"], row["clip_id"]): row for row in csv.DictReader(stream)}


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader(); writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, default=Path(r"D:\chrome downloads\Original_Proposed_Model_Predictions.csv"))
    parser.add_argument("--cache-root", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    cases = json.loads((args.output_dir / "selected_cases.json").read_text(encoding="utf-8"))
    predictions = load_prediction_map(args.predictions)
    recording_rows, window_rows = [], []
    unavailable = "Unavailable: supplied published CSV has final recording probability only; no held-out expert/calibration/fusion/temporal trace was supplied."
    for case in cases:
        if not case.get("available"):
            continue
        prediction = predictions[(case["split"], case["clip_id"])]
        cache_path = args.cache_root / case["split"] / case["clip_id"]
        if not cache_path.is_file():
            raise FileNotFoundError(f"Selected CSV recording is absent from cache: {cache_path}")
        import numpy as np
        cache = np.load(cache_path, allow_pickle=True)
        n_windows = int(cache["n_windows"])
        trace = {"case_id": case["case_id"], "recording_id": case["clip_id"], "speaker": prediction["speaker"], "actual_label": prediction["actual_class"], "condition": prediction["condition"], "n_windows": n_windows, "duration_seconds": "unavailable_from_feature_cache", "final_ai_probability": prediction["probability"], "threshold": prediction["threshold"], "predicted_class": prediction["predicted_class"], "outcome": prediction["outcome"], "cnn_raw": "", "cqcc_raw": "", "f0_raw": "", "cnn_calibrated": "", "cqcc_calibrated": "", "f0_calibrated": "", "nine_fusion_features": "", "reference_logit": "", "reference_ai_probability": "", "temporal_correction": "", "final_logit": "", "trace_status": unavailable}
        recording_rows.append(trace)
        for index in range(n_windows):
            window_rows.append({"case_id": case["case_id"], "recording_id": case["clip_id"], "window_index": index + 1, "start_seconds": f"{index * 0.5:.2f}", "end_seconds": f"{index * 0.5 + 1.0:.2f}", "cnn_raw": "", "cqcc_raw": "", "f0_raw": "", "cnn_calibrated": "", "cqcc_calibrated": "", "f0_calibrated": "", "nine_fusion_features": "", "reference_logit": "", "reference_ai_probability": "", "temporal_correction": "", "final_logit": "", "final_ai_probability": "", "trace_status": unavailable})
    recording_fields = list(recording_rows[0]) if recording_rows else []
    window_fields = list(window_rows[0]) if window_rows else []
    write_csv(args.output_dir / "architecture_trace.csv", recording_rows, recording_fields)
    write_csv(args.output_dir / "window_level_trace.csv", window_rows, window_fields)
    print(f"Saved {len(recording_rows)} recording traces and {len(window_rows)} window scaffolds.")


if __name__ == "__main__":
    main()
