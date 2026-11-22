"""Command-line entry point.

Examples
--------
python main.py --data data/raw                 # merge every CSV part in a folder and run the full pipeline
python main.py --data a.csv b.csv --max-rows 100000
python main.py --app                           # launch the Streamlit interface
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import config
from src import analysis, data_loader, fairness, policy, visualization as viz
from src import pipeline
from src.utils import ensure_dir, get_logger, pct

log = get_logger("main")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Credit risk & loan default prediction")
    parser.add_argument("--data", nargs="*", help="CSV files or a folder holding the CSV parts")
    parser.add_argument("--target", default=None, help="Target column (auto-detected if omitted)")
    parser.add_argument("--time-col", default=None, help="Optional date column for out-of-time split")
    parser.add_argument("--max-rows", type=int, default=None, help="Stratified cap on rows used")
    parser.add_argument("--app", action="store_true", help="Launch the Streamlit app instead")
    return parser.parse_args()


def resolve_sources(items):
    """Turn --data arguments into a list of CSV paths."""
    if not items:
        return data_loader.find_csv_parts(config.RAW_DIR) or data_loader.find_csv_parts(config.SAMPLE_DIR)
    paths = []
    for item in items:
        path = Path(item)
        paths.extend(data_loader.find_csv_parts(path) if path.is_dir() else [path])
    return paths


def save_figures(results, pol, df, target, folder: Path) -> None:
    """Write every dashboard chart to outputs/figures (also used in the report)."""
    ensure_dir(folder)
    model = results["primary_model"]
    y = results["test"][target].to_numpy()
    overview = analysis.dataset_overview(df, target)
    figs = {
        "01_class_balance": viz.plot_target_distribution(overview["default_rate"]),
        "02_missing_values": viz.plot_missing(analysis.missing_table(df, 20)),
        "03_tier_summary": viz.plot_tier_summary(pol["summary"]),
        "04_score_distribution": viz.plot_score_distribution(pol["pd"], y, *results["thresholds"]),
        "05_roc": viz.plot_roc(results["roc"], {n: m["test"]["ROC-AUC"] for n, m in results["metrics"].items()}),
        "06_calibration": viz.plot_calibration(results["calibration"]),
        "07_ks": viz.plot_ks(y, pol["pd"]),
        "08_iv": viz.plot_importance(results["iv_table"], "iv", "Information value (top features)"),
        "09_gbm_importance": viz.plot_importance(results["gbm_importance"], "auc_drop",
                                                 "GBM permutation importance (AUC drop)"),
        "10_confusion": viz.plot_confusion(pol["confusion"], results["thresholds"][1]),
        "11_correlations": viz.plot_correlations(analysis.correlation_with_target(df, target)),
    }
    if "risk_matrix" in pol:
        figs["12_risk_heatmap"] = viz.plot_risk_heatmap(pol["risk_matrix"])
    if "Installment_to_Income" in results["test"].columns:
        figs["13_default_by_iti"] = viz.plot_default_by_bins(
            analysis.default_rate_by_bins(results["train"]["Installment_to_Income"], results["train"][target]),
            "Installment_to_Income", overview["default_rate"])
    for col, table in pol["fairness"].items():
        figs[f"14_air_{col}"] = viz.plot_air(table, col)
    for name, fig in figs.items():
        fig.savefig(folder / f"{name}.png", bbox_inches="tight")
    log.info("Saved %d figures to %s", len(figs), folder)


def run_cli(args: argparse.Namespace) -> None:
    sources = resolve_sources(args.data)
    if not sources:
        sys.exit("No CSV files found. Put the data parts in data/raw/ or pass --data.")
    df = data_loader.load_csv_parts(sources)
    target = args.target or data_loader.detect_target_column(df)
    if not target:
        sys.exit("Could not detect a binary target column; pass --target.")
    id_col = data_loader.detect_id_column(df)
    results = pipeline.run_pipeline(df, target, id_col, args.time_col, args.max_rows)

    scores_valid = results["scores"]["valid"][results["primary_model"]]
    approve, decline = config.APPROVE_PD, config.DECLINE_PD
    pol_spec = pipeline.evaluate_policy(results, results["primary_model"], approve, decline)
    sug_a, sug_d = policy.suggest_thresholds(scores_valid)
    pol_sug = pipeline.evaluate_policy(results, results["primary_model"], sug_a, sug_d)
    results["thresholds"] = (sug_a, sug_d)

    out = ensure_dir(config.OUTPUT_DIR)
    summary = {
        "rows_total": results["n_full"], "rows_used": results["n_used"], "split": results["split_mode"],
        "primary_model": results["primary_model"], "metrics": results["metrics"],
        "thresholds_spec": [approve, decline], "thresholds_suggested_80pct_automation": [sug_a, sug_d],
        "impact_spec_thresholds": pol_spec["impact"], "impact_suggested_thresholds": pol_sug["impact"],
        "tier_summary_spec": pol_spec["summary"].astype({"tier": str}).to_dict("records"),
        "tier_summary_suggested": pol_sug["summary"].astype({"tier": str}).to_dict("records"),
        "dti_policy": pol_sug.get("dti_policy"),
        "excluded_protected": results["excluded"]["protected"],
        "engineered_features": results["engineered"],
        "n_predictors": len(results["predictors"]),
        "scorecard_features": len(results["bundle"].scorecard_features),
        "gbm_trees": int(results["bundle"].gbm.n_iter_),
        "monotonic_constraints": results["bundle"].monotonic_used,
        "fairness": {c: t.astype({"group": str}).to_dict("records") for c, t in pol_sug["fairness"].items()},
        "fairness_spec_thresholds": {c: t.astype({"group": str}).to_dict("records") for c, t in pol_spec["fairness"].items()},
    }
    (out / "results_summary.json").write_text(json.dumps(summary, indent=2, default=float))
    results["iv_table"].to_csv(out / "information_value.csv", index=False)
    results["gbm_importance"].to_csv(out / "gbm_permutation_importance.csv", index=False)
    results["scorecard_importance"].to_csv(out / "scorecard_importance.csv", index=False)
    pol_sug["queue"].to_csv(out / "underwriting_queue.csv", index=False)
    pipeline.reason_codes_for_declined(results, pol_sug).to_csv(out / "adverse_action_reasons.csv", index=False)
    save_figures(results, pol_sug, df, target, config.FIGURE_DIR)

    for name, m in results["metrics"].items():
        t = m["test"]
        log.info("%s | test AUC %.3f  KS %.3f  Brier %.4f", name, t["ROC-AUC"], t["KS"], t["Brier"])
    log.info("Primary model: %s | automation %s | approved-book default rate %s (baseline %s)",
             results["primary_model"], pct(pol_sug["impact"]["automation_rate"]),
             pct(pol_sug["impact"]["approved_book_default_rate"]), pct(pol_sug["impact"]["baseline_default_rate"]))


def main() -> None:
    args = parse_args()
    if args.app:
        subprocess.run([sys.executable, "-m", "streamlit", "run", str(config.PROJECT_ROOT / "app.py")], check=False)
        return
    try:
        run_cli(args)
    except data_loader.DataValidationError as exc:
        sys.exit(f"Data error: {exc}")


if __name__ == "__main__":
    main()
