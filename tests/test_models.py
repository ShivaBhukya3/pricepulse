"""Unit tests verifying causal recovery, edge-case safety, diagnostics, and optimiser guardrails."""

import numpy as np
import pandas as pd
import pytest

from src.generate_data import CATEGORY_SPECS, generate_pricing_dataset
from src.models import (
    compute_residual_diagnostics,
    compute_vif_table,
    evaluate_all_categories,
    fit_causal_dml,
    fit_naive_ols,
    run_placebo_test,
)
from src.optimizer import generate_price_curve, optimize_price


@pytest.fixture(scope="module")
def retail_df():
    return generate_pricing_dataset(seed=42)


def test_dataset_integrity(retail_df):
    assert not retail_df.isna().any().any()
    assert (retail_df["price"] > 0).all()
    assert (retail_df["quantity"] >= 1).all()
    assert set(retail_df["category"].unique()) == set(CATEGORY_SPECS.keys())


@pytest.mark.parametrize("cv_strategy", ["kfold", "blocked"])
def test_causal_dml_recovers_ground_truth(retail_df, cv_strategy):
    for category, spec in CATEGORY_SPECS.items():
        cat_df = retail_df[retail_df["category"] == category]
        res = fit_causal_dml(cat_df, cv_strategy=cv_strategy)
        err = abs(res.elasticity - spec["true_elasticity"])
        assert err < 0.16, (
            f"{category} ({cv_strategy}): causal estimate {res.elasticity:.3f} deviated from "
            f"ground truth {spec['true_elasticity']:.3f} by {err:.3f}"
        )


def test_causal_dml_beats_naive_ols(retail_df):
    summary = evaluate_all_categories(retail_df)
    naive_mae = summary["Naive Abs Error"].mean()
    causal_mae = summary["Causal Abs Error"].mean()
    assert causal_mae < naive_mae * 0.25, (
        f"Expected Causal DML MAE ({causal_mae:.3f}) far below Naive OLS MAE ({naive_mae:.3f})"
    )


def test_naive_ols_confounded_positive_bias(retail_df):
    groc = retail_df[retail_df["category"] == "Groceries"]
    naive = fit_naive_ols(groc)
    assert naive.elasticity > 0.0


def test_dml_handles_missing_confounders_and_nat_dates():
    rng = np.random.default_rng(7)
    df_missing = pd.DataFrame(
        {
            "date": pd.to_datetime(["2025-01-01", "invalid_date"] * 30, errors="coerce"),
            "price": np.linspace(100, 150, 60) + rng.normal(0, 6, 60),
            "quantity": np.maximum(5, 220 - np.linspace(0, 80, 60) + rng.normal(0, 5, 60)),
            "unit_cogs": 60.0,
            "ad_spend": rng.uniform(500, 2500, 60),
        }
    )
    df_missing.loc[3, "ad_spend"] = np.nan
    res = fit_causal_dml(df_missing, confounder_cols=["log_ad_spend", "season_sin", "season_cos"])
    assert np.isfinite(res.elasticity)
    assert res.elasticity < 0.0


def test_zero_variance_price_raises_value_error():
    flat_df = pd.DataFrame(
        {
            "date": pd.date_range("2025-01-01", periods=30, freq="D"),
            "price": np.full(30, 500.0),
            "quantity": np.linspace(100, 130, 30),
            "unit_cogs": 300.0,
        }
    )
    with pytest.raises(ValueError, match="variation"):
        fit_causal_dml(flat_df)


def test_hac_diagnostics_and_placebo_refutation(retail_df):
    elec = retail_df[retail_df["category"] == "Electronics"]
    res_hac = fit_causal_dml(elec, cv_strategy="blocked", cov_type="HAC")
    diag = compute_residual_diagnostics(res_hac)
    assert 0.5 < diag.durbin_watson < 3.5
    assert 0.0 <= diag.jb_pvalue <= 1.0
    assert 0.0 <= diag.bp_pvalue <= 1.0
    assert len(diag.qq_theoretical) == len(diag.residuals) == res_hac.n_obs

    placebo = run_placebo_test(res_hac, n_iter=150, seed=42)
    assert abs(placebo.placebo_mean) < 0.05
    assert placebo.empirical_pvalue < 0.02


def test_vif_table_computes_cleanly(retail_df):
    cat_df = retail_df[retail_df["category"] == "Electronics"]
    vif = compute_vif_table(cat_df)
    assert "Feature" in vif.columns and "VIF" in vif.columns
    assert (vif["VIF"] >= 1.0).all()


def test_optimizer_guardrails_and_loss_making_sku():
    res_elastic = optimize_price(
        base_price=1600.0,
        base_qty=160.0,
        unit_cogs=760.0,
        elasticity=-2.20,
        min_pct=-0.30,
        max_pct=0.30,
    )
    assert res_elastic.optimal.monthly_profit >= res_elastic.current.monthly_profit
    assert not res_elastic.is_inelastic_trap
    assert not res_elastic.cost_floor_exceeds_max_bound

    res_inelastic = optimize_price(
        base_price=450.0,
        base_qty=340.0,
        unit_cogs=335.0,
        elasticity=-0.60,
        min_pct=-0.30,
        max_pct=0.30,
    )
    assert res_inelastic.hit_upper_bound
    assert res_inelastic.is_inelastic_trap

    res_loss = optimize_price(
        base_price=100.0,
        base_qty=50.0,
        unit_cogs=150.0,
        elasticity=-1.50,
        min_pct=-0.30,
        max_pct=0.30,
    )
    assert res_loss.cost_floor_exceeds_max_bound
    assert res_loss.optimal.price >= 150.0 * 1.01

    curve = generate_price_curve(1600.0, 160.0, 760.0, -2.20, horizon_days=14)
    assert len(curve) == 100
    assert (curve["horizon_days"] == 14).all()


def test_evaluate_all_categories_syncs_horizon(retail_df):
    out = evaluate_all_categories(retail_df, horizon_days=14, cv_strategy="blocked")
    assert "14d Revenue (INR)" in out.columns
    assert "14d Profit Lift (INR)" in out.columns
    assert "Optimal Price (INR)" in out.columns
