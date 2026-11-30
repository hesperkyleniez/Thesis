# Held-Out Test-Case Generation and Error Analysis

## Purpose

This pipeline selects reproducible best, average, borderline, and worst cases
from the saved held-out recording-level predictions. It uses the stored decision
threshold (`0.455` in the source CSV), never refits a model, and never changes
the held-out labels or probabilities.

## Inputs used

- Published recording-level predictions: `D:\chrome downloads\Original_Proposed_Model_Predictions.csv`
- Held-out feature cache: `D:\Thesissss\features\test` and `test_degraded`
- Development-speaker configuration: `D:\Thesissss\code\config.py`
- Frozen fusion/temporal artifacts: used only as provenance in this stage. They
  are not used to overwrite or regenerate published final scores.

The cache contains seven non-evaluation reference records per split. They are
not in the published prediction CSV and are automatically excluded by the
CSV-first selection process.

## Run

```powershell
cd D:\New\Thesis
python generate_test_cases.py --output-dir test_case_analysis
python architecture_error_analysis.py --output-dir test_case_analysis
python plot_test_case_results.py --output-dir test_case_analysis
python -m unittest -v test_error_analysis.py
```

## Outputs

- `test_case_results.csv`: paper-ready table with exactly `Test Case`,
  `Result`, and `Remarks` columns.
- `selected_cases.json`: machine-readable source rows and deterministic
  selection metadata for every selected case.
- `error_summary_by_condition.csv`: clean and individual degraded-condition
  confusion counts and error rates.
- `test_case_selection_rules.json`: recorded threshold and selection rules.
- `architecture_trace.csv` and `window_level_trace.csv`: cache-aligned trace
  scaffolds for selected recordings.
- `selected_case_final_probabilities.png` and `error_rate_by_condition.png`:
  visualizations derived solely from verified final probabilities and outcomes.

## Architecture-trace limitation

The supplied published CSV contains only final recording-level probabilities.
It does not include held-out raw CNN-GRU, CQCC, or F0 scores; calibrated expert
scores; nine fusion features; reference logits; or temporal corrections.

Accordingly, the trace CSVs deliberately leave those fields empty and set
`trace_status` to an explicit unavailable message. This prevents unsupported
claims about where an individual false positive or false negative first arose.
The cached feature tensors alone cannot reconstruct the originally published
expert and temporal values without rerunning an exactly version-matched frozen
pipeline and demonstrating parity with the stored prediction CSV.

When a validated held-out window-level trace is supplied, extend
`architecture_error_analysis.py` to ingest it and enforce these checks before
writing paper-ready diagnostic claims:

1. one-to-one recording/window alignment across the three experts;
2. final logit = reference logit + temporal correction;
3. sigmoid(final logit) = final probability;
4. final probability and threshold reproduce the saved CSV class/outcome.

## Interpretation limits

The selected cases are observed examples, not new tuning data. A final-only
recording prediction can establish TP/TN/FP/FN but cannot establish that an
expert, calibration, fusion, temporal correction, or a particular acoustic
factor caused an individual error.
