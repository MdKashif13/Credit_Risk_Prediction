"""Central configuration and constants for the Credit Risk project."""
from pathlib import Path

# ---------------------------------------------------------------- paths
PROJECT_ROOT = Path(__file__).resolve().parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
SAMPLE_DIR = PROJECT_ROOT / "data" / "sample"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
FIGURE_DIR = OUTPUT_DIR / "figures"
RAW_FILE_PATTERN = "*.csv"

# ---------------------------------------------------------------- schema
DEFAULT_TARGET_CANDIDATES = ["TARGET", "target", "default", "Default", "loan_status", "is_default"]
ID_COLUMN_CANDIDATES = ["SK_ID_CURR", "id", "ID", "loan_id", "application_id"]
DAYS_EMPLOYED_SENTINEL = 365243  # Home Credit placeholder for "not employed"

# Columns that may never be used as predictors (fair-lending mandate).
# Matching is case-insensitive substring based, so it also works on new datasets.
PROTECTED_KEYWORDS = [
    "gender", "sex", "race", "religion", "marital", "family_status",
    "ethnic", "nationality", "days_birth", "age",
]
# Columns used only to audit fairness (Adverse Impact Ratio).
AUDIT_PREFERRED = ["CODE_GENDER", "NAME_FAMILY_STATUS", "DAYS_BIRTH"]

# Leakage guard: any column containing these words is dropped from predictors.
LEAKAGE_KEYWORDS = ["collection", "post_origination", "repayment", "recovery", "chargeoff", "days_past_due"]

# ---------------------------------------------------------------- modelling
RANDOM_STATE = 42
TEST_SIZE = 0.20
VALID_SIZE = 0.20
MAX_BINS = 10
MIN_BIN_SHARE = 0.02          # smallest allowed WoE bin (share of rows)
RARE_CATEGORY_SHARE = 0.01
IV_MIN = 0.02                 # features below this are dropped from the scorecard
IV_SUSPICIOUS = 0.5           # IV above this is flagged as possible leakage
LOGREG_C = 0.5
GBM_PARAMS = dict(max_iter=300, learning_rate=0.06, max_leaf_nodes=24,
                  min_samples_leaf=100, l2_regularization=1.0,
                  early_stopping=True, validation_fraction=0.1,
                  n_iter_no_change=20)
# +1 = default risk may only rise with the feature, -1 = may only fall.
MONOTONIC_CONSTRAINTS = {
    "EXT_SOURCE_1": -1, "EXT_SOURCE_2": -1, "EXT_SOURCE_3": -1,
    "Credit_to_Income": 1, "Installment_to_Income": 1,
    "Employment_Years": -1,
}

# ---------------------------------------------------------------- policy
APPROVE_PD = 0.02             # spec page 2: auto-approve below 2%
DECLINE_PD = 0.06             # spec page 2: auto-decline above 6%
TARGET_AUTOMATION_RATE = 0.80
BASELINE_DEFAULT_RATE = 0.048
TARGET_DEFAULT_RATE = 0.039
HIGH_DTI_LIMIT = 0.42
AIR_THRESHOLD = 0.80
MIN_GROUP_SIZE = 100
TOP_REASON_CODES = 4

# ---------------------------------------------------------------- app
MAX_TRAIN_ROWS_APP = 100_000  # default cap in the web app (memory friendly)
LGD = 0.45                    # loss given default used for credit-loss estimates
# Instalment-to-Income = AMT_ANNUITY * PAYMENTS_PER_YEAR / income. The spec's formula
# Monthly_Payment / (Income / 12) equals 12. In the Home Credit file AMT_ANNUITY and
# AMT_INCOME_TOTAL are on a scale where 12 gives ratios above 1 for 99% of rows, so 1 is
# the default here; set 12 for datasets whose payment column really is monthly.
PAYMENTS_PER_YEAR = 1
