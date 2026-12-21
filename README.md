# PricePulse v2: Dynamic Pricing & Causal Elasticity Simulator

**PricePulse** is an end-to-end Data Science web application that estimates **causal Price Elasticity of Demand (PED)** across Indian e-commerce categories, refutes spurious correlations, checks econometric assumptions, and simulates bounded profit-maximising price points.

---

## Business Problem

In retail and e-commerce pricing, naive log-log regression severely misestimates price elasticity because of **omitted-variable bias (confounding)**: during festive periods (Republic Day, Holi, Independence Day, Navratri/Diwali, Year-End), customer demand surges *at the same time* sellers tighten discounts or raise prices. Naive OLS mistakes this co-movement for price tolerance—often estimating *positive* elasticities where higher prices appear to increase volume.

PricePulse isolates exogenous price variation from observed confounders using **Cross-Fitted Double Machine Learning (Frisch-Waugh-Lovell orthogonalisation)** with configurable **Blocked Time-Series CV** and **HAC (Newey-West)** robust standard errors.

---

## Key Features (v2)

1. **Confounder-Controlled Dataset (`src/generate_data.py`):**
   - Deterministic 2-year daily retail dataset (`3,655` rows across 5 categories; 2024–2025 including leap year 2024) with known ground-truth elasticities (`-0.60` to `-2.20`) so model recovery can be unit-tested.
   - Bundled as `data/pricing_data.csv` for zero-dependency portability; automatically reads/writes Parquet when `pyarrow` or `fastparquet` is installed.
   - **Custom CSV Upload** with duplicate-column protection, `NaT` date filtering, automatic `ad_spend` / `competitor_price_index` log transforms, and median imputation for missing confounders.

2. **Causal Elasticity Engine & Diagnostics (`src/models.py`):**
   - **Baseline:** Naive Log-Log OLS (`ln(Q) ~ ln(P)`).
   - **Causal DML:** 5-fold cross-fitted Partially Linear Regression using `RidgeCV` (`SimpleImputer` + `StandardScaler`) or `HistGradientBoostingRegressor`.
   - **Time-Series Controls:** Toggle between **Blocked Time-Series CV** (5 contiguous blocks, default) and **Shuffled K-Fold**, plus **HC3** vs. **HAC (Newey-West, up to 7-day lag)** standard errors.
   - **Refutation & Diagnostics:** Placebo permutation test (`n=200`), Variance Inflation Factor (VIF), Durbin-Watson autocorrelation, Jarque-Bera normality, Breusch-Pagan heteroskedasticity, Residuals vs. Fitted, and Normal Q-Q plots.

3. **Bounded Profit Optimiser & Exports (`src/optimizer.py` & `app.py`):**
   - Maximises horizon-synced net profit $\Pi(P) = (P - C) \cdot Q_0 (P / P_0)^{\hat{\epsilon}}$ within configurable local guardrails (`±10%` to `±40%`).
   - Detects both the **inelastic pricing trap** (`|ε| < 1`) and **loss-making SKUs** where unit cost exceeds the upper price bound (clamping slider defaults safely).
   - Historical 7-day rolling Price & Demand trend with amber festive peak shading.
   - One-click **CSV downloads** for both the single-category simulation curve and full portfolio recommendations.
   - Uses Streamlit's current `width="stretch"` / `width="content"` API (`streamlit>=1.50.0,<2.0.0`).

---

## Verified Benchmark Results

### Single-Seed Run (`seed=42`, Blocked Time-Series CV, HC3, 30-Day Horizon)

| Category | True ε | Naive OLS | Causal DML | 95% CI (Causal) | Optimal Price (Change) | 30d Profit Lift | Inelastic Trap |
|---|---:|---:|---:|---:|---|---|---|
| **Apparel** | -2.200 | +0.021 | **-2.190** | [-2.265, -2.116] | ₹1,398.40 (-20.3%) | ₹298,277 (+5.5%) | No |
| **Beauty & Personal Care** | -1.150 | +0.743 | **-1.274** | [-1.355, -1.193] | ₹1,192.33 (+30.0%) | ₹364,058 (+10.4%) | No |
| **Electronics** | -1.800 | +0.504 | **-1.864** | [-1.945, -1.783] | ₹14,671.14 (+7.3%) | ₹68,412 (+0.4%) | No |
| **Groceries** | -0.600 | +0.877 | **-0.618** | [-0.700, -0.536] | ₹621.14 (+30.0%) | ₹1,212,967 (+70.4%) | Yes (capped) |
| **Home & Kitchen** | -1.450 | +0.694 | **-1.477** | [-1.553, -1.401] | ₹2,849.35 (+9.4%) | ₹21,366 (+0.3%) | No |

* **Blocked Time-Series CV:** Naive MAE `2.0078` vs. Causal DML MAE `0.0486` (**97.6% bias reduction**)
* **Shuffled K-Fold CV:** Naive MAE `2.0078` vs. Causal DML MAE `0.0418` (**97.9% bias reduction**)

### Econometric Diagnostics & Placebo Refutation (`seed=42`, Blocked TS CV + HAC, `n=200` shuffles)

| Category | Causal ε | HAC SE | DW | Jarque-Bera p | Breusch-Pagan p | Placebo Mean | Placebo p |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Apparel** | -2.190 | 0.0347 | 1.96 | 0.859 | 0.784 | +0.0017 | 0.0050 |
| **Beauty & Personal Care** | -1.274 | 0.0418 | 1.95 | 0.028 | 0.427 | -0.0002 | 0.0050 |
| **Electronics** | -1.864 | 0.0415 | 1.76 | 0.304 | 0.508 | -0.0004 | 0.0050 |
| **Groceries** | -0.618 | 0.0405 | 1.93 | 0.572 | 0.123 | -0.0024 | 0.0050 |
| **Home & Kitchen** | -1.477 | 0.0373 | 1.96 | 0.155 | 0.761 | -0.0055 | 0.0050 |

### Multi-Seed Monte Carlo Stability (`20` seeds × `5` categories = `100` estimates, Blocked CV, Ridge, HC3)

* **Mean Naive OLS Abs Error:** `2.0248`
* **Mean Causal DML Abs Error:** `0.0269`
* **Empirical 95% CI Coverage:** **`99.0%`** (`99/100` intervals covered true ε)

---

## Project Structure

```text
pricepulse_v2/
├── app.py                      # 4-tab Streamlit dashboard
├── README.md                   # Documentation & verified benchmarks
├── requirements.txt            # streamlit>=1.50.0,<2.0.0 & core DS stack
├── .gitignore
├── .github/workflows/ci.yml    # Automated py_compile + pytest workflow
├── data/
│   └── pricing_data.csv        # 3,655-row deterministic retail dataset
├── src/
│   ├── __init__.py
│   ├── generate_data.py        # Synthetic data generator (Parquet/CSV handling)
│   ├── models.py               # Naive OLS, DML (Blocked/K-Fold, HC3/HAC), diagnostics, placebo, MC
│   └── optimizer.py            # Bounded profit maximiser with inelastic & loss-making guardrails
└── tests/
    └── test_models.py          # 10 unit tests covering accuracy, edge cases, diagnostics, optimiser
```

---

## Run Locally & Deploy Free on Streamlit Community Cloud

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pytest -v
streamlit run app.py
```

1. Push the contents of `pricepulse_v2/` to a public GitHub repository.
2. Open [share.streamlit.io](https://share.streamlit.io), sign in with GitHub, click **New app**, pick your repo and `main` branch, set **Main file path** to `app.py`, and click **Deploy**.
