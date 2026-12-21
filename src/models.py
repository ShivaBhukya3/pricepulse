"""Statistical and Causal Price Elasticity Estimation Engine.

Implements:
1. Naive Log-Log OLS (deliberately exposed to omitted-variable bias).
2. Causal Double Machine Learning (DML) via 5-fold cross-fitting
   (Shuffled K-Fold or Contiguous Blocked Time-Series CV) and
   Frisch-Waugh-Lovell orthogonalisation with HC3 or HAC (Newey-West) SEs.
3. Econometric residual diagnostics (Durbin-Watson, Jarque-Bera, Breusch-Pagan, Q-Q).
4. Causal refutation via placebo permutation testing and multi-seed coverage checks.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.diagnostic import het_breuschpagan
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.stats.stattools import durbin_watson, jarque_bera

from src.optimizer import optimize_price

DEFAULT_CONFOUNDERS = [
    "is_festive",
    "is_weekend",
    "season_sin",
    "season_cos",
    "log_competitor_price_index",
    "log_ad_spend",
]


@dataclass
class ElasticityResult:
    method: str
    elasticity: float
    std_err: float
    ci_low: float
    ci_high: float
    p_value: float
    r_squared: float
    rmse: float
    n_obs: int
    x_values: np.ndarray
    y_values: np.ndarray
    y_pred: np.ndarray
    cv_strategy: str = "kfold"
    cov_type: str = "HC3"
    full_fitted: np.ndarray | None = None
    full_residuals: np.ndarray | None = None


@dataclass
class ResidualDiagnostics:
    durbin_watson: float
    jb_stat: float
    jb_pvalue: float
    skewness: float
    excess_kurtosis: float
    bp_stat: float
    bp_pvalue: float
    fitted: np.ndarray
    residuals: np.ndarray
    qq_theoretical: np.ndarray
    qq_ordered: np.ndarray
    qq_slope: float
    qq_intercept: float


@dataclass
class PlaceboResult:
    observed_elasticity: float
    placebo_slopes: np.ndarray
    placebo_mean: float
    placebo_std: float
    empirical_pvalue: float
    n_iter: int


def prepare_features(df_cat: pd.DataFrame) -> pd.DataFrame:
    """Create log-transformed target, price, and derived calendar/confounder features."""
    work = df_cat.copy()
    if "date" in work.columns:
        work["date"] = pd.to_datetime(work["date"], errors="coerce")
        work = work.sort_values("date").reset_index(drop=True)

    work = work[(work["price"] > 0) & (work["quantity"] > 0)].copy()
    work["log_price"] = np.log(work["price"].astype(float))
    work["log_quantity"] = np.log(work["quantity"].astype(float))

    if "competitor_price_index" in work.columns:
        comp_num = pd.to_numeric(work["competitor_price_index"], errors="coerce")
        work["log_competitor_price_index"] = np.log(np.clip(comp_num, 1e-6, None))
    if "ad_spend" in work.columns:
        ad_num = pd.to_numeric(work["ad_spend"], errors="coerce")
        work["log_ad_spend"] = np.log1p(np.clip(ad_num, 0.0, None))
    if "date" in work.columns:
        dt = pd.to_datetime(work["date"], errors="coerce")
        if dt.notna().any() and ("season_sin" not in work.columns or "season_cos" not in work.columns):
            doy = dt.dt.dayofyear.to_numpy(dtype=float)
            work["season_sin"] = np.sin(2.0 * np.pi * doy / 365.25)
            work["season_cos"] = np.cos(2.0 * np.pi * doy / 365.25)
        if dt.notna().any() and "is_weekend" not in work.columns:
            work["is_weekend"] = np.where(dt.notna(), (dt.dt.dayofweek >= 5).astype(float), np.nan)

    return work.reset_index(drop=True)


def _fit_robust_ols(y: np.ndarray, x: np.ndarray, cov_type: str = "HC3"):
    """Fit simple OLS with intercept using HC3 or Newey-West (HAC) covariance."""
    if len(y) < 10:
        raise ValueError("Need at least 10 valid observations to fit OLS.")
    if float(np.std(x)) < 1e-9:
        raise ValueError(
            "Price (or residualised price) has near-zero variation in the selected window; "
            "widen the date range or include observations with price changes."
        )
    X = sm.add_constant(x)
    if cov_type.upper() == "HAC":
        maxlags = min(7, max(1, len(y) // 10))
        return sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": maxlags}), X
    return sm.OLS(y, X).fit(cov_type="HC3"), X


def fit_naive_ols(df_cat: pd.DataFrame, cov_type: str = "HC3") -> ElasticityResult:
    """Estimate biased price elasticity using unadjusted Log-Log OLS."""
    work = prepare_features(df_cat)
    x = work["log_price"].to_numpy(dtype=float)
    y = work["log_quantity"].to_numpy(dtype=float)

    model, X = _fit_robust_ols(y, x, cov_type=cov_type)
    ci = model.conf_int(alpha=0.05)
    y_pred = model.predict(X)
    residuals = y - y_pred
    rmse = float(np.sqrt(np.mean(residuals ** 2)))

    return ElasticityResult(
        method="Naive Log-Log OLS",
        elasticity=float(model.params[1]),
        std_err=float(model.bse[1]),
        ci_low=float(ci[1, 0]),
        ci_high=float(ci[1, 1]),
        p_value=float(model.pvalues[1]),
        r_squared=float(model.rsquared),
        rmse=rmse,
        n_obs=int(len(work)),
        x_values=x,
        y_values=y,
        y_pred=y_pred,
        cv_strategy="none",
        cov_type=cov_type.upper(),
        full_fitted=y_pred,
        full_residuals=residuals,
    )


def _make_nuisance_model(model_type: str = "ridge") -> Pipeline:
    """Build nuisance regressor for DML orthogonalisation (handles missing values safely)."""
    if model_type == "hgb":
        return Pipeline(
            [
                (
                    "reg",
                    HistGradientBoostingRegressor(
                        max_depth=4,
                        learning_rate=0.05,
                        max_iter=150,
                        min_samples_leaf=20,
                        random_state=42,
                    ),
                )
            ]
        )
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("reg", RidgeCV(alphas=np.logspace(-3, 3, 25))),
        ]
    )


def _build_cv_splits(n_samples: int, n_splits: int, cv_strategy: str):
    """Create train/validation index splits using shuffled K-Fold or contiguous time blocks."""
    splits = min(n_splits, max(2, n_samples // 15))
    if cv_strategy == "blocked":
        all_idx = np.arange(n_samples)
        blocks = np.array_split(all_idx, splits)
        pairs = []
        for i in range(splits):
            val_idx = blocks[i]
            train_idx = np.concatenate([blocks[j] for j in range(splits) if j != i])
            pairs.append((train_idx, val_idx))
        return pairs

    kf = KFold(n_splits=splits, shuffle=True, random_state=42)
    return list(kf.split(np.arange(n_samples)))


def _filter_usable_confounders(work: pd.DataFrame, confounder_cols: Sequence[str] | None) -> list[str]:
    """Select confounders present in the frame with at least two unique non-null values."""
    candidates = list(DEFAULT_CONFOUNDERS) if confounder_cols is None else list(confounder_cols)
    seen: set[str] = set()
    usable: list[str] = []
    for col in candidates:
        if col in seen or col not in work.columns:
            continue
        seen.add(col)
        series = pd.to_numeric(work[col], errors="coerce")
        if series.notna().sum() >= 10 and series.nunique(dropna=True) > 1:
            usable.append(col)
    return usable


def fit_causal_dml(
    df_cat: pd.DataFrame,
    confounder_cols: Sequence[str] | None = None,
    n_splits: int = 5,
    nuisance_model: str = "ridge",
    cv_strategy: str = "kfold",
    cov_type: str = "HC3",
) -> ElasticityResult:
    """Estimate causal price elasticity via Cross-Fitted Double Machine Learning (PLR)."""
    work = prepare_features(df_cat)
    available = _filter_usable_confounders(work, confounder_cols)

    if not available:
        return fit_naive_ols(df_cat, cov_type=cov_type)

    X_conf = work[available].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    log_p = work["log_price"].to_numpy(dtype=float)
    log_q = work["log_quantity"].to_numpy(dtype=float)

    n_samples = len(work)
    if float(np.std(log_p)) < 1e-9:
        raise ValueError(
            "Price has zero variation in the selected window; elasticity cannot be identified."
        )

    split_pairs = _build_cv_splits(n_samples, n_splits=n_splits, cv_strategy=cv_strategy)

    p_hat = np.zeros(n_samples, dtype=float)
    q_hat = np.zeros(n_samples, dtype=float)

    for train_idx, val_idx in split_pairs:
        model_p = _make_nuisance_model(nuisance_model)
        model_q = _make_nuisance_model(nuisance_model)

        model_p.fit(X_conf[train_idx], log_p[train_idx])
        model_q.fit(X_conf[train_idx], log_q[train_idx])

        p_hat[val_idx] = model_p.predict(X_conf[val_idx])
        q_hat[val_idx] = model_q.predict(X_conf[val_idx])

    p_resid = log_p - p_hat
    q_resid = log_q - q_hat

    final_ols, X_final = _fit_robust_ols(q_resid, p_resid, cov_type=cov_type)
    ci = final_ols.conf_int(alpha=0.05)

    elasticity = float(final_ols.params[1])
    q_full_pred = q_hat + elasticity * p_resid
    full_resid = log_q - q_full_pred

    ss_res = float(np.sum(full_resid ** 2))
    ss_tot = float(np.sum((log_q - np.mean(log_q)) ** 2))
    full_r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 0 else 0.0
    full_rmse = float(np.sqrt(np.mean(full_resid ** 2)))

    cv_label = "Blocked TS" if cv_strategy == "blocked" else "K-Fold"
    return ElasticityResult(
        method=f"Causal DML ({cv_label}, {cov_type.upper()})",
        elasticity=elasticity,
        std_err=float(final_ols.bse[1]),
        ci_low=float(ci[1, 0]),
        ci_high=float(ci[1, 1]),
        p_value=float(final_ols.pvalues[1]),
        r_squared=full_r2,
        rmse=full_rmse,
        n_obs=int(n_samples),
        x_values=p_resid,
        y_values=q_resid,
        y_pred=final_ols.predict(X_final),
        cv_strategy=cv_strategy,
        cov_type=cov_type.upper(),
        full_fitted=q_full_pred,
        full_residuals=full_resid,
    )


def compute_residual_diagnostics(result: ElasticityResult) -> ResidualDiagnostics:
    """Compute autocorrelation, normality, heteroskedasticity, and Q-Q plot arrays."""
    resid = (
        result.full_residuals
        if result.full_residuals is not None
        else (result.y_values - result.y_pred)
    )
    fitted = (
        result.full_fitted
        if result.full_fitted is not None
        else result.y_pred
    )

    dw = float(durbin_watson(resid))
    jb_stat, jb_p, skew, kurt = jarque_bera(resid)
    excess_kurt = float(kurt - 3.0)

    exog_bp = sm.add_constant(result.x_values)
    bp_stat, bp_p, _, _ = het_breuschpagan(resid, exog_bp)

    (osm, osr), (slope, intercept, _) = stats.probplot(resid, dist="norm")
    return ResidualDiagnostics(
        durbin_watson=dw,
        jb_stat=float(jb_stat),
        jb_pvalue=float(jb_p),
        skewness=float(skew),
        excess_kurtosis=excess_kurt,
        bp_stat=float(bp_stat),
        bp_pvalue=float(bp_p),
        fitted=np.asarray(fitted, dtype=float),
        residuals=np.asarray(resid, dtype=float),
        qq_theoretical=np.asarray(osm, dtype=float),
        qq_ordered=np.asarray(osr, dtype=float),
        qq_slope=float(slope),
        qq_intercept=float(intercept),
    )


def run_placebo_test(
    causal_result: ElasticityResult,
    n_iter: int = 200,
    seed: int = 42,
) -> PlaceboResult:
    """Permutation refutation test: randomly shuffle residualised prices."""
    rng = np.random.default_rng(seed)
    p = causal_result.x_values - np.mean(causal_result.x_values)
    q = causal_result.y_values - np.mean(causal_result.y_values)
    denom = float(np.dot(p, p))
    if denom < 1e-12:
        raise ValueError("Residualised price variance is too low for placebo testing.")

    slopes = np.empty(n_iter, dtype=float)
    for i in range(n_iter):
        p_perm = rng.permutation(p)
        slopes[i] = float(np.dot(p_perm, q) / denom)

    obs = float(causal_result.elasticity)
    emp_p = float((np.sum(np.abs(slopes) >= abs(obs)) + 1) / (n_iter + 1))
    return PlaceboResult(
        observed_elasticity=obs,
        placebo_slopes=slopes,
        placebo_mean=float(np.mean(slopes)),
        placebo_std=float(np.std(slopes, ddof=1)),
        empirical_pvalue=emp_p,
        n_iter=int(n_iter),
    )


def compute_vif_table(
    df_cat: pd.DataFrame,
    confounder_cols: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Calculate Variance Inflation Factor (VIF) for log_price and confounders."""
    work = prepare_features(df_cat)
    usable_conf = _filter_usable_confounders(work, confounder_cols)
    cols = ["log_price"] + [c for c in usable_conf if c != "log_price"]

    design = work[cols].apply(pd.to_numeric, errors="coerce").copy()
    for c in cols:
        if design[c].isna().any():
            design[c] = design[c].fillna(design[c].median())

    non_const = [c for c in cols if design[c].std() > 1e-9]
    if len(non_const) < 2:
        return pd.DataFrame(
            {"Feature": non_const, "VIF": [1.0] * len(non_const), "Collinearity": ["Low"] * len(non_const)}
        )

    X = sm.add_constant(design[non_const])
    rows = []
    for idx, col in enumerate(non_const, start=1):
        val = float(variance_inflation_factor(X.values, idx))
        status = "Low" if val < 5 else ("Moderate" if val < 10 else "High")
        rows.append({"Feature": col, "VIF": round(val, 2), "Collinearity": status})
    return pd.DataFrame(rows).sort_values("VIF", ascending=False).reset_index(drop=True)


def classify_elasticity(elasticity: float) -> tuple[str, str]:
    """Map causal elasticity into strategic pricing regimes."""
    abs_e = abs(elasticity)
    if abs_e < 0.90:
        return (
            "Inelastic (Pricing Power)",
            "Demand is relatively insensitive to price hikes. Test controlled price increases (+5% to +15%) while monitoring customer retention.",
        )
    if abs_e <= 1.15:
        return (
            "Unit Elastic (Balanced)",
            "Revenue stays roughly flat across small price shifts. Focus on margin-accretive price tweaks and cost reduction.",
        )
    return (
        "Elastic (Volume Sensitive)",
        "Customers respond strongly to price changes. Avoid blanket hikes; test targeted discounts or bundles to drive profitable volume.",
    )


def evaluate_all_categories(
    df: pd.DataFrame,
    confounder_cols: Sequence[str] | None = None,
    nuisance_model: str = "ridge",
    cv_strategy: str = "kfold",
    cov_type: str = "HC3",
    horizon_days: int = 30,
    min_pct: float = -0.30,
    max_pct: float = 0.30,
) -> pd.DataFrame:
    """Fit Naive OLS, Causal DML, and bounded profit optimiser across all categories."""
    records = []
    rev_col = f"{int(horizon_days)}d Revenue (INR)"
    lift_col = f"{int(horizon_days)}d Profit Lift (INR)"
    lift_pct_col = f"{int(horizon_days)}d Profit Lift (%)"

    for category, grp in df.groupby("category", sort=True):
        if len(grp) < 15 or float(grp["price"].std()) < 1e-9:
            continue
        naive = fit_naive_ols(grp, cov_type=cov_type)
        causal = fit_causal_dml(
            grp,
            confounder_cols=confounder_cols,
            nuisance_model=nuisance_model,
            cv_strategy=cv_strategy,
            cov_type=cov_type,
        )
        regime, action = classify_elasticity(causal.elasticity)

        avg_price = float(grp["price"].mean())
        avg_cogs = float(grp["unit_cogs"].mean()) if "unit_cogs" in grp.columns else avg_price * 0.65
        avg_daily_qty = float(grp["quantity"].mean())
        horizon_rev = avg_price * avg_daily_qty * int(horizon_days)
        gross_margin_pct = ((avg_price - avg_cogs) / avg_price) * 100.0 if avg_price > 0 else 0.0

        opt = optimize_price(
            base_price=avg_price,
            base_qty=avg_daily_qty,
            unit_cogs=avg_cogs,
            elasticity=causal.elasticity,
            min_pct=min_pct,
            max_pct=max_pct,
            horizon_days=int(horizon_days),
        )

        row = {
            "Category": category,
            "Naive Elasticity": round(naive.elasticity, 3),
            "Causal Elasticity": round(causal.elasticity, 3),
            "Causal CI 95% Low": round(causal.ci_low, 3),
            "Causal CI 95% High": round(causal.ci_high, 3),
            "Causal p-value": causal.p_value,
            "Causal R2": round(causal.r_squared, 3),
            "Avg Price (INR)": round(avg_price, 2),
            "Unit COGS (INR)": round(avg_cogs, 2),
            "Optimal Price (INR)": round(opt.optimal.price, 2),
            "Recommended Change (%)": round(opt.optimal.price_change_pct, 1),
            "Gross Margin (%)": round(gross_margin_pct, 1),
            rev_col: round(horizon_rev, 0),
            lift_col: round(opt.profit_lift_inr, 0),
            lift_pct_col: round(opt.profit_lift_pct, 1),
            "Inelastic Trap": bool(opt.is_inelastic_trap),
            "Pricing Regime": regime,
            "Recommended Strategy": action,
        }
        if "true_elasticity" in grp.columns and grp["true_elasticity"].notna().all():
            true_e = float(grp["true_elasticity"].iloc[0])
            row["True Elasticity"] = round(true_e, 3)
            row["Naive Abs Error"] = round(abs(naive.elasticity - true_e), 3)
            row["Causal Abs Error"] = round(abs(causal.elasticity - true_e), 3)

        records.append(row)

    return pd.DataFrame(records)


def run_monte_carlo_coverage(
    n_seeds: int = 20,
    nuisance_model: str = "ridge",
    cv_strategy: str = "blocked",
    cov_type: str = "HC3",
) -> pd.DataFrame:
    """Measure empirical MAE and 95% CI coverage across independent synthetic draws."""
    from src.generate_data import CATEGORY_SPECS, generate_pricing_dataset

    rows = []
    for seed in range(1, n_seeds + 1):
        sim_df = generate_pricing_dataset(seed=seed)
        for cat, spec in CATEGORY_SPECS.items():
            sub = sim_df[sim_df["category"] == cat]
            true_e = spec["true_elasticity"]
            naive = fit_naive_ols(sub, cov_type=cov_type)
            causal = fit_causal_dml(
                sub,
                nuisance_model=nuisance_model,
                cv_strategy=cv_strategy,
                cov_type=cov_type,
            )
            covered = (causal.ci_low <= true_e <= causal.ci_high)
            rows.append(
                {
                    "seed": seed,
                    "category": cat,
                    "true_e": true_e,
                    "naive_err": abs(naive.elasticity - true_e),
                    "causal_err": abs(causal.elasticity - true_e),
                    "covered_95": bool(covered),
                }
            )
    return pd.DataFrame(rows)
