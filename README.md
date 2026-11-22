# Credit Risk Underwriting & Loan Default Prediction

Supervised binary classification of loan applications (Default = 1) with a WoE logistic-regression
scorecard and monotonic gradient boosting, a 3-tier decision policy (auto-approve / manual review /
auto-decline), a fair-lending audit (Adverse Impact Ratio), adverse-action reason codes and a Streamlit
web interface that works on any uploaded loan dataset.

## Project structure
```
credit_risk_project/
├── main.py                  # CLI entry point (full pipeline, saves outputs/) ; `python main.py --app` starts the web app
├── app.py                   # Streamlit interface
├── config.py                # paths, thresholds, model parameters
├── requirements.txt  Dockerfile  .streamlit/config.toml
├── data/
│   ├── raw/                 # put the CSV part(s) here (all *.csv are merged automatically)
│   ├── processed/
│   └── sample/              # 20k-row stratified sample so the app runs out of the box
├── src/
│   ├── data_loader.py       # read / merge CSV parts, validation, target detection
│   ├── feature_engineering.py  # data fixes, engineered features, protected / leakage column rules
│   ├── preprocessing.py     # train/valid/test split (out-of-time if a date column exists), WoE encoder
│   ├── modeling.py          # WoE logistic regression + monotonic gradient boosting + calibration
│   ├── evaluation.py        # ROC-AUC, Gini, KS, Brier, calibration table, confusion/cost
│   ├── fairness.py          # Adverse Impact Ratio audit
│   ├── explainability.py    # reason codes from the scorecard
│   ├── policy.py            # tier routing, threshold search, business KPIs
│   ├── analysis.py          # EDA tables, risk grades and bands
│   ├── visualization.py     # all matplotlib charts
│   ├── pipeline.py          # orchestration shared by CLI and app
│   └── utils.py
├── tests/                   # unit tests + app smoke test
└── outputs/                 # figures, metrics JSON, scored queues (created by main.py)
```

## Quick start
```bash

      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
# copy application_train_part_1.csv and application_train_part_2.csv into data/raw/
streamlit run app.py                                   # web app
python main.py                                         # or: batch run, writes outputs/
python main.py --data data/raw --max-rows 100000       # optional arguments
python tests/test_core.py                              # unit tests (also works with pytest)
```
In the app: choose **Upload CSV file(s)** (several parts of one dataset can be selected together and are
merged) or **Bundled / data/raw files**, confirm the target / ID / exclusions, press **Train / refresh models**.
Thresholds, model choice and fairness slices update the dashboard instantly without retraining.

### What a dataset needs
A CSV with a 0/1 default column (auto-detected: `TARGET`, `default`, `loan_status`, ... or chosen manually)
and at least 500 rows with 50+ cases of each class. Any other columns are used as predictors. Engineered
features (instalment-to-income, credit-to-income, employment years, recent inquiries, thin-file flag) are
created only when the needed Home Credit style columns exist. Protected attributes (gender, age, marital
status, race, religion...) are detected by column name and never used as predictors; they feed the fairness audit.

## Deployment
**Streamlit Community Cloud (free):** push this folder to GitHub (large CSVs in `data/raw` are git-ignored; the
bundled sample is committed), then create an app at share.streamlit.io with main file `app.py`. Free tier has
about 1 GB RAM, so keep the "Max rows used for training" sidebar value at 100,000 or lower for large uploads.

**Docker (any cloud / VM):**
```bash
docker build -t credit-risk .
docker run -p 8501:8501 credit-risk
```
Works the same on Render, Railway, Azure Web Apps, Google Cloud Run or Hugging Face Spaces (Docker, port 8501).

## Notes and limitations
- The Home Credit file has no date column, so the spec's out-of-time split falls back to a stratified 60/20/20 split.
  Pick a date column in the sidebar for a true out-of-time split.
- Interest rate, revolving utilization and credit-history length are not in this file; see the report for the substitutes.
- The spec thresholds (2% / 6%) assume a 4.8% default portfolio. This file defaults at 8.1%, so the app starts with
  thresholds tuned for 80% automation and offers a one-click reset to the spec values.
- Calibrated gradient-boosting scores come from isotonic regression and therefore take a limited set of distinct values.
