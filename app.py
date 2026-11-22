"""Streamlit interface: upload loan data, train models, explore risk, fairness and decisions.

Run locally:  streamlit run app.py
"""
import io

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

import config
from src import analysis, data_loader, evaluation, explainability, fairness, pipeline, policy
from src import visualization as viz
from src.utils import dataframe_fingerprint, pct

st.set_page_config(page_title="Credit Risk Underwriting", page_icon="🏦", layout="wide")


# ----------------------------------------------------------------- helpers
def show(fig) -> None:
    """Render a matplotlib figure and free its memory."""
    st.pyplot(fig)
    plt.close(fig)


@st.cache_data(show_spinner="Reading and merging CSV files...")
def load_uploaded(file_bytes: tuple, names: tuple) -> pd.DataFrame:
    """Merge one or more uploaded CSV parts into a single table (cached by file content)."""
    sources = []
    for raw, name in zip(file_bytes, names):
        buffer = io.BytesIO(raw)
        buffer.name = name
        sources.append(buffer)
    return data_loader.load_csv_parts(sources)


@st.cache_data(show_spinner="Loading bundled data...")
def load_bundled():
    """Data found in data/raw (all parts merged) or the bundled sample."""
    return data_loader.load_default_data()


def binary_columns(df: pd.DataFrame) -> list:
    """Columns that could serve as a 0/1 default flag."""
    return [c for c in df.columns if data_loader.is_binary(df[c])]


# ----------------------------------------------------------------- sidebar
def sidebar_data() -> pd.DataFrame:
    """Data source selection; returns the loaded dataframe or stops the app."""
    st.sidebar.header("1. Data")
    source = st.sidebar.radio("Source", ["Upload CSV file(s)", "Bundled / data/raw files"])
    df = None
    if source == "Upload CSV file(s)":
        files = st.sidebar.file_uploader("Browse for CSV file(s)", type=["csv"], accept_multiple_files=True,
                                         help="If one dataset is split in several files, upload them together; "
                                              "they are merged automatically (headers must match).")
        if files:
            try:
                df = load_uploaded(tuple(f.getvalue() for f in files), tuple(f.name for f in files))
            except data_loader.DataValidationError as exc:
                st.sidebar.error(str(exc))
    else:
        df = load_bundled()
        if df is None:
            st.sidebar.warning("No CSV found in data/raw or data/sample.")
    if df is None:
        st.title("Credit Risk Underwriting & Loan Default Prediction")
        st.info("Upload a loan-application CSV (with a 0/1 default column) in the sidebar to begin. "
                "All charts, models and decisions update for the data you provide.")
        st.stop()
    st.sidebar.success(f"{len(df):,} rows x {df.shape[1]} columns")
    return df


def sidebar_settings(df: pd.DataFrame) -> dict:
    """Modelling settings chosen by the user."""
    st.sidebar.header("2. Model settings")
    candidates = binary_columns(df)
    if not candidates:
        st.error("No binary (0/1) column found, so there is no default flag to predict.")
        st.stop()
    detected = data_loader.detect_target_column(df)
    target = st.sidebar.selectbox("Default flag (target)", candidates,
                                  index=candidates.index(detected) if detected in candidates else 0)
    other_cols = [c for c in df.columns if c != target]
    detected_id = data_loader.detect_id_column(df)
    id_options = ["(none)"] + other_cols
    id_col = st.sidebar.selectbox("ID column", id_options,
                                  index=id_options.index(detected_id) if detected_id in id_options else 0)
    time_options = ["(none - stratified split)"] + other_cols
    time_col = st.sidebar.selectbox("Date column for out-of-time split", time_options)
    exclude = st.sidebar.multiselect("Extra columns to exclude from predictors", other_cols,
                                     help="Protected attributes (gender, age, marital status...) and leakage "
                                          "columns are excluded automatically.")
    max_rows = st.sidebar.number_input("Max rows used for training (0 = all)", min_value=0,
                                       value=min(config.MAX_TRAIN_ROWS_APP, len(df)) if len(df) > config.MAX_TRAIN_ROWS_APP else 0,
                                       step=10_000, help="Stratified sample; keeps the app responsive on small servers.")
    ppy = st.sidebar.number_input("Payments per year in the instalment column", min_value=1, max_value=52,
                                  value=int(config.PAYMENTS_PER_YEAR),
                                  help="12 if the payment column is monthly (spec formula), 1 if already annual.")
    return {"target": target, "id_col": None if id_col == "(none)" else id_col,
            "time_col": None if time_col.startswith("(none") else time_col,
            "exclude": exclude, "max_rows": int(max_rows) or None, "ppy": float(ppy)}


def train_if_requested(df: pd.DataFrame, settings: dict) -> None:
    """Train when the button is pressed; keep results in session_state."""
    key = f"{dataframe_fingerprint(df)}|{sorted(settings.items(), key=lambda kv: kv[0])}"
    if st.sidebar.button("Train / refresh models", type="primary"):
        bar = st.progress(0.0, text="Starting...")
        try:
            results = pipeline.run_pipeline(
                df, settings["target"], settings["id_col"], settings["time_col"], settings["max_rows"],
                settings["exclude"], progress=lambda f, m: bar.progress(min(f, 1.0), text=m),
                payments_per_year=settings["ppy"])
        except data_loader.DataValidationError as exc:
            bar.empty()
            st.error(f"Data problem: {exc}")
            st.stop()
        bar.empty()
        scores = results["scores"]["valid"][results["primary_model"]]
        st.session_state.update(results=results, results_key=key, model_choice=results["primary_model"])
        set_thresholds(*policy.suggest_thresholds(scores))
    if st.session_state.get("results_key") not in (None, key):
        st.sidebar.warning("Settings or data changed since the last training. Press the button to refresh.")


def set_thresholds(approve: float, decline: float) -> None:
    """Store thresholds (fractions) as slider percentages, clipped to the slider ranges."""
    st.session_state["approve_pd"] = float(min(max(round(approve * 100, 1), 0.1), 50.0))
    st.session_state["decline_pd"] = float(min(max(round(decline * 100, 1), 0.1), 90.0))


def suggest_callback() -> None:
    results = st.session_state["results"]
    scores = results["scores"]["valid"][st.session_state["model_choice"]]
    set_thresholds(*policy.suggest_thresholds(scores))


def spec_callback() -> None:
    set_thresholds(config.APPROVE_PD, config.DECLINE_PD)


def sidebar_policy(results: dict) -> dict:
    """Policy controls (thresholds, model) that re-run instantly without retraining."""
    st.sidebar.header("3. Decision policy")
    models = list(results["scores"]["test"])
    model = st.sidebar.selectbox("Scoring model", models, key="model_choice")
    approve = st.sidebar.slider("Auto-approve if PD below (%)", 0.1, 50.0, step=0.1, key="approve_pd")
    decline = st.sidebar.slider("Auto-decline if PD above (%)", 0.1, 90.0, step=0.1, key="decline_pd")
    st.sidebar.button("Thresholds for 80% automation", on_click=suggest_callback)
    st.sidebar.button("Reset to spec thresholds (2% / 6%)", on_click=spec_callback)
    if decline < approve:
        st.sidebar.error("Decline threshold must be above the approve threshold.")
        st.stop()
    test = results["test"]
    defaults = fairness.default_audit_columns(list(test.columns))
    categorical = [c for c in test.columns if c != results["target"]
                   and not pd.api.types.is_numeric_dtype(test[c]) and test[c].nunique() <= 25]
    # defaults (e.g. the numeric DAYS_BIRTH age column) must always be selectable
    options = sorted(set(categorical) | set(defaults))
    audit = st.sidebar.multiselect("Fairness audit slices", options, default=defaults)
    return {"model": model, "approve": approve / 100, "decline": decline / 100, "audit": audit}


# ----------------------------------------------------------------- tabs
def tab_executive(results: dict, pol: dict, ctl: dict) -> None:
    impact, overview = pol["impact"], results["overview"]
    st.subheader("Portfolio & policy outcome (hold-out test set)")
    c = st.columns(5)
    c[0].metric("Applications scored", f"{len(results['test']):,}")
    c[1].metric("Portfolio default rate", pct(impact["baseline_default_rate"]))
    c[2].metric("Approved-book default rate", pct(impact["approved_book_default_rate"]),
                f"{-impact['default_rate_reduction_bps']:.0f} bps vs portfolio", delta_color="inverse")
    c[3].metric("Automated decision rate", pct(impact["automation_rate"]),
                f"target {pct(config.TARGET_AUTOMATION_RATE, 0)}", delta_color="off")
    c[4].metric("Instant-approval rate", pct(impact["instant_approval_rate"]))
    d = st.columns(4)
    d[0].metric("Auto-decline rate", pct(impact["decline_rate"]))
    d[1].metric("Defaulters caught by decline", f"{impact['defaulters_caught_by_decline']:,}")
    d[2].metric("Good customers declined", f"{impact['good_customers_declined']:,}")
    if "credit_loss_avoided" in impact:
        d[3].metric(f"Credit loss avoided (LGD {config.LGD:.0%})", f"{impact['credit_loss_avoided']:,.0f}")
    show(viz.plot_tier_summary(pol["summary"]))
    table = pol["summary"].copy()
    table["tier"] = table["tier"].astype(str)
    st.dataframe(table.style.format({"mean_pd": "{:.2%}", "observed_default_rate": "{:.2%}", "share": "{:.1%}"}))
    st.caption(f"Split: {results['split_mode']}. Rows used: {results['n_used']:,} of {results['n_full']:,}. "
               f"Spec targets: default rate {pct(config.BASELINE_DEFAULT_RATE)} to {pct(config.TARGET_DEFAULT_RATE)}, "
               f"{pct(config.TARGET_AUTOMATION_RATE, 0)} automation.")


def tab_risk_bands(results: dict, pol: dict) -> None:
    st.subheader("Risk bands")
    y = results["test"][results["target"]].to_numpy()
    grade_table = pd.DataFrame({"grade": pol["grades"].to_numpy(), "pd": pol["pd"], "y": y}).groupby("grade").agg(
        applications=("y", "size"), mean_pd=("pd", "mean"), observed_default_rate=("y", "mean")).reset_index()
    left, right = st.columns(2)
    with left:
        if "risk_matrix" in pol:
            show(viz.plot_risk_heatmap(pol["risk_matrix"]))
        else:
            st.info("Instalment-to-income needs annuity and income columns, which this dataset lacks.")
    with right:
        st.markdown("**Risk grades (PD quintiles)**")
        st.dataframe(grade_table.style.format({"mean_pd": "{:.2%}", "observed_default_rate": "{:.2%}"}))
        if "dti_policy" in pol:
            p = pol["dti_policy"]
            st.metric(f"Applicants above {p['limit']:.0%} instalment-to-income",
                      pct(p["share_above_limit"]), f"default rate {pct(p['default_rate_above'])}", delta_color="off")
            st.caption("Policy: require co-signer or collateral verification above this limit.")
    if "Installment_to_Income" in results["train"].columns:
        table = analysis.default_rate_by_bins(results["train"]["Installment_to_Income"], results["train"][results["target"]])
        show(viz.plot_default_by_bins(table, "Installment_to_Income", results["overview"]["default_rate"]))


def tab_eda(results: dict) -> None:
    st.subheader("Exploratory data analysis")
    eda, target, ov = results["eda"], results["target"], results["overview"]
    c = st.columns(4)
    c[0].metric("Rows", f"{ov['rows']:,}")
    c[1].metric("Columns", ov["columns"])
    c[2].metric("Default rate", pct(ov["default_rate"]))
    c[3].metric("Missing cells", pct(ov["missing_cells_pct"], 1))
    left, right = st.columns(2)
    with left:
        show(viz.plot_target_distribution(ov["default_rate"]))
    with right:
        if len(results["missing"]):
            show(viz.plot_missing(results["missing"].head(15)))
    nums = analysis.numeric_columns(eda, [target])
    cats = analysis.categorical_columns(eda)
    left, right = st.columns(2)
    with left:
        if nums:
            col = st.selectbox("Numeric variable", nums, key="eda_num")
            show(viz.plot_numeric_by_target(eda, col, target))
    with right:
        if cats:
            col = st.selectbox("Categorical variable", cats, key="eda_cat")
            show(viz.plot_default_by_category(analysis.default_rate_by_category(eda, col, target), col, ov["default_rate"]))
    if len(nums) >= 2:
        x_default = "AMT_INCOME_TOTAL" if "AMT_INCOME_TOTAL" in nums else nums[0]
        y_default = "AMT_CREDIT" if "AMT_CREDIT" in nums else nums[1]
        a, b = st.columns(2)
        x_col = a.selectbox("Scatter X", nums, index=nums.index(x_default))
        y_col = b.selectbox("Scatter Y", nums, index=nums.index(y_default))
        positive = eda[(eda[x_col] > 0) & (eda[y_col] > 0)]
        if len(positive) > 50:
            show(viz.plot_income_vs_loan(positive, x_col, y_col, target))
    show(viz.plot_correlations(analysis.correlation_with_target(eda, target)))
    with st.expander("Data preview"):
        st.dataframe(eda.head(100))


def tab_model(results: dict, pol: dict, ctl: dict) -> None:
    st.subheader("Model performance")
    rows = []
    for name, splits in results["metrics"].items():
        for split, m in splits.items():
            rows.append({"model": name, "split": split, **m})
    st.dataframe(pd.DataFrame(rows).style.format(precision=4))
    st.caption(f"Primary model (best validation AUC): {results['primary_model']}. "
               f"{len(results['predictors'])} predictors; scorecard keeps {len(results['bundle'].scorecard_features)} "
               f"after the information-value filter; {results['bundle'].gbm.n_iter_} boosted trees; "
               f"monotonic constraints on {len(results['bundle'].monotonic_used)} features.")
    y = results["test"][results["target"]].to_numpy()
    aucs = {n: m["test"]["ROC-AUC"] for n, m in results["metrics"].items()}
    a, b, c = st.columns(3)
    with a:
        show(viz.plot_roc(results["roc"], aucs))
    with b:
        show(viz.plot_calibration(results["calibration"]))
    with c:
        show(viz.plot_ks(y, pol["pd"]))
    show(viz.plot_score_distribution(pol["pd"], y, ctl["approve"], ctl["decline"]))
    left, right = st.columns(2)
    with left:
        show(viz.plot_importance(results["iv_table"], "iv", "Information value (WoE binning)"))
    with right:
        show(viz.plot_importance(results["gbm_importance"], "auc_drop", "GBM permutation importance"))
    feature = st.selectbox("Inspect WoE bins for feature", results["bundle"].scorecard_features)
    table = results["bundle"].encoder.tables_[feature]
    show(viz.plot_woe_bins(table, feature))
    st.dataframe(table[["bin", "total", "bad", "default_rate", "woe"]])

    st.subheader("Error analysis")
    a, b = st.columns(2)
    loss = a.number_input("Loss per missed default (FN)", min_value=0.0, value=100_000.0, step=10_000.0)
    margin = b.number_input("Margin lost per wrongly declined customer (FP)", min_value=0.0, value=10_000.0, step=1_000.0)
    counts = pol["confusion"]
    left, right = st.columns(2)
    with left:
        show(viz.plot_confusion(counts, ctl["decline"]))
    with right:
        cost = evaluation.error_cost_summary(counts, loss, margin)
        st.metric("False negatives (critical)", f"{counts['FN']:,}", f"cost {cost['FN cost']:,.0f}", delta_color="off")
        st.metric("False positives (opportunity)", f"{counts['FP']:,}", f"cost {cost['FP cost']:,.0f}", delta_color="off")
        st.metric("Total error cost", f"{cost['Total cost']:,.0f}")

    st.subheader("Fair-lending audit (Adverse Impact Ratio)")
    st.caption("Protected attributes are never used as predictors; they are only used here to compare approval rates. "
               f"AIR below {config.AIR_THRESHOLD:.2f} is flagged for review.")
    if not pol["fairness"]:
        st.info("No audit slices selected or available in this dataset.")
    for col, table in pol["fairness"].items():
        left, right = st.columns(2)
        with left:
            show(viz.plot_air(table, col))
        with right:
            st.dataframe(table.style.format({"approval_rate": "{:.1%}", "air": "{:.3f}",
                                             "observed_default_rate": "{:.1%}"}, na_rep="-"))


def tab_underwriting(results: dict, pol: dict) -> None:
    st.subheader("Underwriting decision queue (manual review, highest PD first)")
    queue = pol["queue"]
    st.dataframe(queue.style.format({"predicted_pd": "{:.2%}"}))
    st.download_button("Download review queue (CSV)", queue.to_csv(index=False), "underwriting_queue.csv")
    st.subheader("Adverse-action reason codes (auto-declined applications)")
    declined = pipeline.reason_codes_for_declined(results, pol)
    st.dataframe(declined.style.format({"predicted_pd": "{:.2%}"}))
    st.download_button("Download adverse-action reasons (CSV)", declined.to_csv(index=False), "adverse_action_reasons.csv")
    scored = pd.DataFrame({"tier": pol["tiers"].astype(str), "predicted_pd": pol["pd"],
                           "risk_grade": pol["grades"].to_numpy(), results["target"]: results["test"][results["target"]]})
    if results.get("id_col") and results["id_col"] in results["test"].columns:
        scored.insert(0, results["id_col"], results["test"][results["id_col"]])
    st.download_button("Download all scored test applications (CSV)", scored.to_csv(index=False), "scored_applications.csv")
    st.caption("Reason codes come from the WoE scorecard: the features that raise the applicant's default log-odds "
               "the most relative to the average applicant.")


# ----------------------------------------------------------------- main
def main() -> None:
    st.title("Credit Risk Underwriting & Loan Default Prediction")
    df = sidebar_data()
    settings = sidebar_settings(df)
    train_if_requested(df, settings)
    results = st.session_state.get("results")
    if results is None:
        st.info("Check the settings in the sidebar, then press **Train / refresh models**.")
        with st.expander("Raw data preview", expanded=True):
            st.dataframe(df.head(50))
        st.stop()
    ctl = sidebar_policy(results)
    pol = pipeline.evaluate_policy(results, ctl["model"], ctl["approve"], ctl["decline"], ctl["audit"])
    tabs = st.tabs(["1 Executive", "2 Risk Bands", "3 EDA", "4 ML & Fairness", "5 Underwriting"])
    with tabs[0]:
        tab_executive(results, pol, ctl)
    with tabs[1]:
        tab_risk_bands(results, pol)
    with tabs[2]:
        tab_eda(results)
    with tabs[3]:
        tab_model(results, pol, ctl)
    with tabs[4]:
        tab_underwriting(results, pol)


main()
