"""Command-line experiment runner."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import joblib
from .data import load_csv, make_demo_data
from .modeling import fit_experiment


def run(input_path: str | None, output_dir: str, demo: bool = False, seed: int = 42) -> dict:
    frame = make_demo_data(seed=seed) if demo else load_csv(input_path)
    result = fit_experiment(frame, seed=seed)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump({
        "classifier": result["model"], "anomaly_detector": result["anomaly_model"],
        "feature_names": result["feature_names"]
    }, out / "models.joblib")
    result["predictions"].to_csv(out / "test_predictions.csv", index=False)
    summary = {k: result[k] for k in [
        "macro_f1", "classification_report", "confusion_matrix", "labels",
        "anomaly_precision", "anomaly_recall", "train_run_count", "test_run_count"
    ]}
    (out / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Diesel HP-EGR monitoring experiment")
    parser.add_argument("--input", help="CSV with the documented telemetry schema")
    parser.add_argument("--demo", action="store_true", help="Use deterministic synthetic data")
    parser.add_argument("--output", default="artifacts")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if not args.demo and not args.input:
        parser.error("Provide --demo or --input")
    print(json.dumps(run(args.input, args.output, args.demo, args.seed), indent=2))


if __name__ == "__main__":
    main()
