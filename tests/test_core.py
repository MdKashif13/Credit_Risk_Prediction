"""Unit tests (run with: python -m pytest tests  or  python tests/test_core.py)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import data_loader, fairness, policy, preprocessing, feature_engineering as fe  # noqa: E402


def make_frame(n=3000, seed=0):
    rng = np.random.default_rng(seed)
    score = rng.normal(size=n)
    return pd.DataFrame({"x": score + rng.normal(scale=0.5, size=n), "cat": rng.choice(list("abc"), n),
                         "TARGET": (score + rng.normal(size=n) > 1.4).astype(int)})


def test_woe_signs_and_missing_bin():
    df = make_frame()
    df.loc[:100, "x"] = np.nan
    enc = preprocessing.WoEEncoder().fit(df[["x", "cat"]], df["TARGET"])
    assert enc.iv_["x"] > 0.1
    assert preprocessing.MISSING_LABEL in set(enc.tables_["x"]["bin"])
    out = enc.transform(df[["x", "cat"]])
    assert out.shape == (len(df), 2) and not out.isna().any().any()


def test_tiers_and_thresholds():
    pds = np.round(np.random.default_rng(1).beta(1, 12, 20000), 2)
    a, d = policy.suggest_thresholds(pds, 0.8, 0.1)
    share = (policy.assign_tiers(pds, a, d).astype(str) != policy.TIER_REVIEW).mean()
    assert abs(share - 0.8) < 0.03


def test_air_flags_disadvantaged_group():
    groups = pd.Series(["A"] * 500 + ["B"] * 500)
    approved = np.array([1] * 450 + [0] * 50 + [1] * 250 + [0] * 250)
    table = fairness.adverse_impact_table(groups, approved).set_index("group")
    assert table.loc["A", "flag"] == "PASS" and table.loc["B", "flag"] == "REVIEW"


def test_protected_and_leakage_detection():
    assert fe.is_protected("CODE_GENDER") and fe.is_protected("DAYS_BIRTH") and not fe.is_protected("OWN_CAR_AGE")
    assert fe.is_leaky("collections_contact_log") and not fe.is_leaky("AMT_CREDIT")


def test_split_is_out_of_time_when_date_given():
    df = make_frame(1000)
    df["date"] = np.arange(len(df))
    parts = preprocessing.split_data(df, "TARGET", "date")
    assert parts["train"]["date"].max() < parts["valid"]["date"].min() < parts["test"]["date"].min()


def test_loader_merges_parts_and_validates(tmp_path):
    df = make_frame(1000)
    df.iloc[:500].to_csv(tmp_path / "p1.csv", index=False)
    df.iloc[500:].to_csv(tmp_path / "p2.csv", index=False)
    merged = data_loader.load_csv_parts(data_loader.find_csv_parts(tmp_path))
    assert len(merged) == 1000 and data_loader.detect_target_column(merged) == "TARGET"
    try:
        data_loader.validate_dataset(merged.assign(TARGET=2), "TARGET")
        raise AssertionError("expected a validation error")
    except data_loader.DataValidationError:
        pass


if __name__ == "__main__":
    import tempfile
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(Path(tempfile.mkdtemp())) if "tmp_path" in fn.__code__.co_varnames[:1] else fn()
            print("PASS", name)
