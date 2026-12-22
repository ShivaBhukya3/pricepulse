"""PricePulse: Dynamic Pricing & Causal Elasticity Simulator (v2).

Streamlit web application for estimating causal price elasticity via
Cross-Fitted Double Machine Learning (Frisch-Waugh-Lovell), inspecting
confounding & econometric diagnostics, running placebo refutations, and
simulating bounded profit-maximising price points.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from src.generate_data import DEFAULT_DATA_PATH, ensure_dataset
from src.models import (
    DEFAULT_CONFOUNDERS,
    classify_elasticity,
    compute_residual_diagnostics,
    compute_vif_table,
    evaluate_all_categories,
    fit_causal_dml,
    fit_naive_ols,
    run_placebo_test,
)
from src.optimizer import compute_scenario, generate_price_curve, optimize_price

st.set_page_config(
    page_title="PricePulse | Causal Pricing & Elasticity Simulator",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_data(show_spinner=False)
def load_builtin_data() -> pd.DataFrame:
    df = ensure_dataset(DEFAULT_DATA_PATH)
    df["date"] = pd.to_datetime(df["date"])
    return df


@st.cache_data(show_spinner=False)
def run_category_models(
    df_cat: pd.DataFrame,
    confounder_cols: tuple[str, ...],
    nuisance_model: str,
    cv_strategy: str,
    cov_type: str,
):
    naive = fit_naive_ols(df_cat, cov_type=cov_type)
    causal = fit_causal_dml(
        df_cat,
        confounder_cols=list(confounder_cols) if confounder_cols else None,
        nuisance_model=nuisance_model,
        cv_strategy=cv_strategy,
        cov_type=cov_type,
    )
    vif = compute_vif_table(
        df_cat,
        confounder_cols=list(confounder_cols) if confounder_cols else None,
    )
    diag = compute_residual_diagnostics(causal)
    placebo = run_placebo_test(causal, n_iter=200, seed=42)
    return naive, causal, vif, diag, placebo


@st.cache_data(show_spinner=False)
def run_portfolio_evaluation(
    df: pd.DataFrame,
    confounder_cols: tuple[str, ...],
    nuisance_model: str,
    cv_strategy: str,
    cov_type: str,
    horizon_days: int,
    min_pct: float,
    max_pct: float,
) -> pd.DataFrame:
    return evaluate_all_categories(
        df,
        confounder_cols=list(confounder_cols) if confounder_cols else None,
        nuisance_model=nuisance_model,
        cv_strategy=cv_strategy,
        cov_type=cov_type,
        horizon_days=horizon_days,
        min_pct=min_pct,
        max_pct=max_pct,
    )


def format_inr(value: float) -> str:
    sign = "-" if value < 0 else ""
    abs_val = abs(value)
    if abs_val >= 1e7:
        return f"{sign}₹{abs_val / 1e7:.2f} Cr"
    if abs_val >= 1e5:
        return f"{sign}₹{abs_val / 1e5:.2f} L"
    return f"{sign}₹{abs_val:,.0f}"


def _extract_festive_windows(df_cat: pd.DataFrame) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """Group contiguous festive dates into (start, end) bands for plot shading."""
    if "is_festive" not in df_cat.columns or "date" not in df_cat.columns:
        return []
    sub = df_cat[["date", "is_festive"]].sort_values("date").drop_duplicates("date")
    fest = sub[sub["is_festive"] == 1]["date"].tolist()
    if not fest:
        return []

    windows: list[tuple[pd.Timestamp, pd.Timestamp]] = []
    start = prev = fest[0]
    for dt in fest[1:]:
        if (dt - prev).days <= 1:
            prev = dt
        else:
            windows.append((start, prev))
            start = prev = dt
    windows.append((start, prev))
    return windows


def load_custom_csv(uploaded_file) -> tuple[pd.DataFrame | None, list[str]]:
    raw = pd.read_csv(uploaded_file)
    cols = list(raw.columns)
    if len(cols) < 2:
        st.error("Uploaded CSV must contain at least two columns (Price and Quantity).")
        return None, []

    st.sidebar.markdown("#### Map CSV Columns")
    price_col = st.sidebar.selectbox("Price column", cols, index=0)
    qty_col = st.sidebar.selectbox("Quantity column", cols, index=min(1, len(cols) - 1))

    if price_col == qty_col:
        st.error("Price and Quantity must be mapped to different columns.")
        return None, []

    cat_options = ["(Single Category)"] + cols
    cat_col = st.sidebar.selectbox("Category column (optional)", cat_options, index=0)

    date_options = ["(None)"] + cols
    date_col = st.sidebar.selectbox("Date column (optional)", date_options, index=0)

    cogs_options = ["(Assume 65% of Price)"] + cols
    cogs_col = st.sidebar.selectbox("Unit Cost / COGS column (optional)", cogs_options, index=0)

    mapped_core = {price_col, qty_col, cat_col, date_col, cogs_col}
    numeric_candidates = [
        c for c in cols
        if c not in mapped_core and pd.api.types.is_numeric_dtype(raw[c])
    ]
    selected_confounders = st.sidebar.multiselect(
        "Confounder columns (e.g., ad spend, holiday, competitor price)",
        numeric_candidates,
        default=numeric_candidates[:4],
    )

    mapped = pd.DataFrame()
    mapped["price"] = pd.to_numeric(raw[price_col], errors="coerce")
    mapped["quantity"] = pd.to_numeric(raw[qty_col], errors="coerce")
    mapped["category"] = (
        raw[cat_col].astype(str) if cat_col != "(Single Category)" else "Uploaded Portfolio"
    )

    has_valid_date = date_col != "(None)"
    if has_valid_date:
        mapped["date"] = pd.to_datetime(raw[date_col], errors="coerce")
    else:
        mapped["date"] = pd.date_range("2024-01-01", periods=len(raw), freq="D")

    if cogs_col != "(Assume 65% of Price)":
        mapped["unit_cogs"] = pd.to_numeric(raw[cogs_col], errors="coerce")
    else:
        mapped["unit_cogs"] = mapped["price"] * 0.65

    for col in selected_confounders:
        mapped[col] = pd.to_numeric(raw[col], errors="coerce")

    rows_before = len(mapped)
    drop_subset = ["price", "quantity", "unit_cogs"]
    if has_valid_date:
        drop_subset.append("date")
    mapped = mapped.dropna(subset=drop_subset)
    mapped = mapped[(mapped["price"] > 0) & (mapped["quantity"] > 0)].copy()

    rows_dropped = rows_before - len(mapped)
    if rows_dropped > 0:
        st.sidebar.caption(f"Dropped {rows_dropped:,} rows with missing/invalid price, qty, cost, or date.")

    if len(mapped) < 25:
        st.error("Uploaded CSV needs at least 25 valid rows with positive price and quantity.")
        return None, []

    missing_conf_cols = [c for c in selected_confounders if mapped[c].isna().any()]
    if missing_conf_cols:
        st.sidebar.caption(
            f"Missing values detected in {', '.join(missing_conf_cols)}; "
            "median-imputed for Ridge DML (handled natively by HGB)."
        )

    extra_confs: list[str] = []
    for col in selected_confounders:
        if col == "ad_spend":
            extra_confs.append("log_ad_spend")
        elif col == "competitor_price_index":
            extra_confs.append("log_competitor_price_index")
        else:
            extra_confs.append(col)

    if has_valid_date:
        extra_confs.extend(["season_sin", "season_cos", "is_weekend"])

    return mapped, list(dict.fromkeys(extra_confs))


def main():
    st.title("PricePulse: Dynamic Pricing & Causal Elasticity Simulator")
    st.caption(
        "Separating true price sensitivity from festive and seasonal confounding via "
        "Cross-Fitted Double Machine Learning (Frisch-Waugh-Lovell)."
    )

    st.sidebar.header("Configuration")
    data_mode = st.sidebar.radio(
        "Data Source",
        ["Built-in Retail Dataset (Ground Truth)", "Upload Custom CSV"],
        index=0,
    )

    if data_mode.startswith("Built-in"):
        df = load_builtin_data()
        confounder_cols = list(DEFAULT_CONFOUNDERS)
    else:
        uploaded = st.sidebar.file_uploader("Upload pricing CSV", type=["csv"])
        if uploaded is None:
            st.info(
                "Upload a CSV in the sidebar (minimum columns: Price and Quantity) "
                "or switch back to the built-in retail dataset."
            )
            st.stop()
        df, confounder_cols = load_custom_csv(uploaded)
        if df is None:
            st.stop()

    categories = sorted(df["category"].unique().tolist())
    selected_category = st.sidebar.selectbox("Product Category", categories, index=0)

    min_dt = df["date"].min().date()
    max_dt = df["date"].max().date()
    date_range = st.sidebar.date_input(
        "Date Range",
        value=(min_dt, max_dt),
        min_value=min_dt,
        max_value=max_dt,
    )
    if isinstance(date_range, tuple) and len(date_range) == 2:
        start_dt, end_dt = pd.Timestamp(date_range[0]), pd.Timestamp(date_range[1])
        df_filtered = df[(df["date"] >= start_dt) & (df["date"] <= end_dt)].copy()
    else:
        df_filtered = df.copy()

    st.sidebar.markdown("#### Causal Model Settings")
    nuisance_choice = st.sidebar.selectbox(
        "DML Nuisance Estimator",
        options=["ridge", "hgb"],
        format_func=lambda x: (
            "Regularised Linear (RidgeCV)" if x == "ridge" else "Non-Linear Tree (HistGradientBoosting)"
        ),
    )
    cv_strategy = st.sidebar.selectbox(
        "Cross-Fitting Strategy",
        options=["blocked", "kfold"],
        format_func=lambda x: (
            "Blocked Time-Series CV (5 blocks)" if x == "blocked" else "Shuffled K-Fold (5 folds)"
        ),
        help="Blocked CV holds out contiguous time windows to limit adjacent-day temporal leakage.",
    )
    cov_type = st.sidebar.selectbox(
        "Standard Error Estimator",
        options=["HC3", "HAC"],
        format_func=lambda x: (
            "HC3 (Heteroskedasticity-Robust)" if x == "HC3" else "HAC (Newey-West, up to 7-day lag)"
        ),
    )

    st.sidebar.markdown("#### Optimisation Controls")
    bound_pct = st.sidebar.slider(
        "Optimiser Price Guardrail (±%)",
        min_value=10,
        max_value=40,
        value=30,
        step=5,
        help="Constrains simulated and optimal prices within local bounds where constant elasticity holds.",
    )
    horizon_days = int(st.sidebar.number_input("Forecast Horizon (Days)", min_value=7, max_value=90, value=30))

    df_cat = df_filtered[df_filtered["category"] == selected_category].sort_values("date").copy()
    if len(df_cat) < 25:
        st.warning("Selected date range has fewer than 25 observations. Please widen the date filter.")
        st.stop()

    try:
        naive_res, causal_res, vif_df, diag_res, placebo_res = run_category_models(
            df_cat,
            tuple(confounder_cols),
            nuisance_choice,
            cv_strategy,
            cov_type,
        )
    except ValueError as exc:
        st.error(f"Could not fit elasticity model for **{selected_category}**: {exc}")
        st.stop()

    portfolio_df = run_portfolio_evaluation(
        df_filtered,
        tuple(confounder_cols),
        nuisance_choice,
        cv_strategy,
        cov_type,
        horizon_days,
        -bound_pct / 100.0,
        bound_pct / 100.0,
    )

    base_price = float(df_cat["price"].mean())
    base_qty = float(df_cat["quantity"].mean())
    unit_cogs = float(df_cat["unit_cogs"].mean())

    opt_res = optimize_price(
        base_price=base_price,
        base_qty=base_qty,
        unit_cogs=unit_cogs,
        elasticity=causal_res.elasticity,
        min_pct=-bound_pct / 100.0,
        max_pct=bound_pct / 100.0,
        horizon_days=horizon_days,
    )

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "1. Pricing & Profit Simulator",
            "2. Causal vs. Naive & Placebo",
            "3. Category Elasticity Portfolio",
            "4. Diagnostics & Assumptions",
        ]
    )

    with tab1:
        k1, k2, k3, k4 = st.columns(4)
        k1.metric(
            "Current Avg Price",
            f"₹{base_price:,.2f}",
            f"Unit COGS: ₹{unit_cogs:,.0f}",
            delta_color="off",
            delta_arrow="off",
        )
        k2.metric(
            "Causal Elasticity (ε)",
            f"{causal_res.elasticity:.3f}",
            f"95% CI: [{causal_res.ci_low:.2f}, {causal_res.ci_high:.2f}]",
            delta_color="off",
            delta_arrow="off",
            )
        k3.metric(
            "Optimal Price",
            f"₹{opt_res.optimal.price:,.2f}",
            f"{opt_res.optimal.price_change_pct:+.1f}% vs current",
        )
        k4.metric(
            f"Projected {horizon_days}d Profit Lift",
            format_inr(opt_res.profit_lift_inr),
            f"{opt_res.profit_lift_pct:+.1f}%",
        )

        if opt_res.cost_floor_exceeds_max_bound:
            st.error(
                f"**Loss-Making SKU Guardrail Triggered:** Average unit cost (₹{unit_cogs:,.2f}) "
                f"exceeds the current +{bound_pct}% price ceiling (₹{base_price * (1 + bound_pct / 100):,.2f}). "
                f"Optimal pricing is floored above cost at **₹{opt_res.optimal.price:,.2f} "
                f"({opt_res.optimal.price_change_pct:+.1f}%)**."
            )
        elif opt_res.is_inelastic_trap:
            st.warning(
                f"**Inelastic Guardrail Triggered (|ε| = {abs(causal_res.elasticity):.2f} < 1.0):** "
                f"Because demand for **{selected_category}** is inelastic, an unconstrained mathematical "
                f"optimiser recommends raising prices indefinitely. PricePulse caps the recommendation "
                f"at **+{bound_pct}% (₹{opt_res.max_bound_price:,.2f})** to protect retention and "
                f"local validity of the elasticity estimate."
            )

        st.markdown("#### Interactive What-If Simulator")
        default_sim_pct = int(np.clip(round(opt_res.optimal.price_change_pct), -bound_pct, bound_pct))
        sim_pct = st.slider(
            f"Test a Price Change for {selected_category} (%)",
            min_value=-bound_pct,
            max_value=bound_pct,
            value=default_sim_pct,
            step=1,
        )
        sim_price = max(unit_cogs * 1.01, base_price * (1.0 + sim_pct / 100.0))
        sim_metrics = compute_scenario(
            price=sim_price,
            base_price=base_price,
            base_qty=base_qty,
            unit_cogs=unit_cogs,
            elasticity=causal_res.elasticity,
            horizon_days=horizon_days,
        )

        s1, s2, s3, s4 = st.columns(4)
        s1.metric("Simulated Price", f"₹{sim_metrics.price:,.2f}", f"{sim_metrics.price_change_pct:+.1f}%")
        vol_delta = ((sim_metrics.monthly_quantity / opt_res.current.monthly_quantity) - 1.0) * 100.0
        s2.metric(f"{horizon_days}d Unit Volume", f"{sim_metrics.monthly_quantity:,.0f}", f"{vol_delta:+.1f}%")
        rev_delta = ((sim_metrics.monthly_revenue / opt_res.current.monthly_revenue) - 1.0) * 100.0
        s3.metric(f"{horizon_days}d Revenue", format_inr(sim_metrics.monthly_revenue), f"{rev_delta:+.1f}%")
        prof_delta = ((sim_metrics.monthly_profit / opt_res.current.monthly_profit) - 1.0) * 100.0
        s4.metric(
            f"{horizon_days}d Net Profit",
            format_inr(sim_metrics.monthly_profit),
            f"{prof_delta:+.1f}% (Margin {sim_metrics.gross_margin_pct:.1f}%)",
        )

        curve_df = generate_price_curve(
            base_price=base_price,
            base_qty=base_qty,
            unit_cogs=unit_cogs,
            elasticity=causal_res.elasticity,
            min_pct=-bound_pct / 100.0,
            max_pct=bound_pct / 100.0,
            horizon_days=horizon_days,
        )

        fig_curve = make_subplots(specs=[[{"secondary_y": True}]])
        fig_curve.add_trace(
            go.Scatter(
                x=curve_df["price"],
                y=curve_df["projected_profit"],
                name="Net Profit (₹)",
                line=dict(color="#16a34a", width=3),
                hovertemplate="Price: ₹%{x:,.2f}<br>Net Profit: ₹%{y:,.0f}<extra></extra>",
            ),
            secondary_y=False,
        )
        fig_curve.add_trace(
            go.Scatter(
                x=curve_df["price"],
                y=curve_df["projected_revenue"],
                name="Revenue (₹)",
                line=dict(color="#2563eb", width=2.5, dash="dot"),
                hovertemplate="Price: ₹%{x:,.2f}<br>Revenue: ₹%{y:,.0f}<extra></extra>",
            ),
            secondary_y=True,
        )
        fig_curve.add_vline(x=base_price, line_dash="dash", line_color="#64748b", annotation_text="Current", annotation_position="top left")
        fig_curve.add_vline(x=opt_res.optimal.price, line_dash="solid", line_color="#16a34a", annotation_text="Optimal", annotation_position="top right")
        fig_curve.add_vline(x=sim_metrics.price, line_dash="dot", line_color="#ea580c", annotation_text="Simulated", annotation_position="bottom right")
        fig_curve.update_layout(
            title=f"{selected_category}: {horizon_days}-Day Revenue vs. Net Profit Curve",
            xaxis_title="Unit Price (₹)",
            hovermode="x unified",
            height=420,
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        fig_curve.update_yaxes(title_text="Net Profit (₹)", secondary_y=False)
        fig_curve.update_yaxes(title_text="Revenue (₹)", secondary_y=True)
        st.plotly_chart(fig_curve, width="stretch")

        st.download_button(
            label=f"Download {selected_category} Simulation Curve (CSV)",
            data=curve_df.to_csv(index=False).encode("utf-8"),
            file_name=f"pricepulse_curve_{selected_category.lower().replace(' ', '_').replace('&', 'and')}_{horizon_days}d.csv",
            mime="text/csv",
            width="content",
        )

        st.markdown("#### Historical Price & Demand Trend (Spotting the Confounding Trap)")
        ts_df = df_cat.set_index("date")[["price", "quantity"]].rolling("7D", min_periods=1).mean().reset_index()
        fig_ts = make_subplots(specs=[[{"secondary_y": True}]])
        fig_ts.add_trace(
            go.Scatter(x=ts_df["date"], y=ts_df["quantity"], name="7-Day Avg Quantity", line=dict(color="#2563eb", width=2)),
            secondary_y=False,
        )
        fig_ts.add_trace(
            go.Scatter(x=ts_df["date"], y=ts_df["price"], name="7-Day Avg Price (₹)", line=dict(color="#dc2626", width=2)),
            secondary_y=True,
        )
        for win_start, win_end in _extract_festive_windows(df_cat):
            fig_ts.add_vrect(x0=win_start, x1=win_end, fillcolor="#f59e0b", opacity=0.16, line_width=0)
        fig_ts.update_layout(
            title=f"{selected_category}: Price & Volume Over Time (Amber Bands = Festive Peaks)",
            xaxis_title="Date",
            hovermode="x unified",
            height=360,
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        fig_ts.update_yaxes(title_text="Daily Units Sold (7d avg)", secondary_y=False)
        fig_ts.update_yaxes(title_text="Unit Price ₹ (7d avg)", secondary_y=True)
        st.plotly_chart(fig_ts, width="stretch")

    with tab2:
        st.markdown(f"#### Why Naive Regression Fails on {selected_category}")
        st.info(
            "**The Confounding Trap:** Amber festive bands in Tab 1 show prices and demand "
            "rising *together* during peak retail windows (Diwali, Republic Day, Year-End). "
            "Naive Log-Log OLS mistakes that co-movement for price tolerance—often flipping the "
            "elasticity positive. Cross-Fitted Double Machine Learning removes seasonality, "
            "holidays, competitor pricing, and ad spend before estimating the slope."
        )

        true_val = (
            float(df_cat["true_elasticity"].iloc[0])
            if "true_elasticity" in df_cat.columns and df_cat["true_elasticity"].notna().all()
            else None
        )

        comp_rows = [
            {
                "Model": naive_res.method,
                "Estimated Elasticity": round(naive_res.elasticity, 3),
                "Std Error": round(naive_res.std_err, 4),
                "95% CI": f"[{naive_res.ci_low:.3f}, {naive_res.ci_high:.3f}]",
                "p-value": f"{naive_res.p_value:.2e}",
                "R²": round(naive_res.r_squared, 3),
                "RMSE (log Q)": round(naive_res.rmse, 4),
            },
            {
                "Model": causal_res.method,
                "Estimated Elasticity": round(causal_res.elasticity, 3),
                "Std Error": round(causal_res.std_err, 4),
                "95% CI": f"[{causal_res.ci_low:.3f}, {causal_res.ci_high:.3f}]",
                "p-value": f"{causal_res.p_value:.2e}",
                "R²": round(causal_res.r_squared, 3),
                "RMSE (log Q)": round(causal_res.rmse, 4),
            },
        ]
        if true_val is not None:
            comp_rows[0]["Abs Error vs Truth"] = round(abs(naive_res.elasticity - true_val), 3)
            comp_rows[1]["Abs Error vs Truth"] = round(abs(causal_res.elasticity - true_val), 3)

        st.dataframe(pd.DataFrame(comp_rows), width="stretch", hide_index=True)

        c_left, c_right = st.columns(2)
        with c_left:
            bar_labels = ["Naive OLS", "Causal DML"]
            bar_vals = [naive_res.elasticity, causal_res.elasticity]
            bar_errs = [1.96 * naive_res.std_err, 1.96 * causal_res.std_err]
            bar_colors = ["#ef4444", "#16a34a"]

            if true_val is not None:
                bar_labels.append("Ground Truth")
                bar_vals.append(true_val)
                bar_errs.append(0.0)
                bar_colors.append("#2563eb")

            fig_bar = go.Figure(
                go.Bar(
                    x=bar_labels,
                    y=bar_vals,
                    error_y=dict(type="data", array=bar_errs, visible=True),
                    marker_color=bar_colors,
                    text=[f"{v:.2f}" for v in bar_vals],
                    textposition="outside",
                )
            )
            fig_bar.add_hline(y=0, line_color="#475569", line_width=1)
            fig_bar.update_layout(
                title="Elasticity Estimate Comparison (with 95% CI)",
                yaxis_title="Price Elasticity of Demand (ε)",
                height=390,
            )
            st.plotly_chart(fig_bar, width="stretch")

        with c_right:
            order = np.argsort(causal_res.x_values)
            fig_fwl = go.Figure()
            fig_fwl.add_trace(
                go.Scatter(
                    x=causal_res.x_values,
                    y=causal_res.y_values,
                    mode="markers",
                    name="Orthogonalised Obs",
                    marker=dict(color="#3b82f6", opacity=0.45, size=6),
                )
            )
            fig_fwl.add_trace(
                go.Scatter(
                    x=causal_res.x_values[order],
                    y=causal_res.y_pred[order],
                    mode="lines",
                    name=f"Causal Slope (ε = {causal_res.elasticity:.2f})",
                    line=dict(color="#16a34a", width=3),
                )
            )
            fig_fwl.update_layout(
                title="Frisch-Waugh-Lovell Partial Regression Plot",
                xaxis_title="Residualised Log Price (Confounds Removed)",
                yaxis_title="Residualised Log Quantity (Confounds Removed)",
                height=390,
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            )
            st.plotly_chart(fig_fwl, width="stretch")

        st.markdown("#### Causal Refutation: Placebo Permutation Test")
        fig_placebo = go.Figure()
        fig_placebo.add_trace(
            go.Histogram(
                x=placebo_res.placebo_slopes,
                nbinsx=28,
                name="Permuted Placebo Slopes (n=200)",
                marker_color="#94a3b8",
                opacity=0.85,
            )
        )
        fig_placebo.add_vline(
            x=placebo_res.observed_elasticity,
            line_color="#16a34a",
            line_width=3,
            annotation_text=f"Observed ε = {placebo_res.observed_elasticity:.2f}",
            annotation_position="top right",
        )
        fig_placebo.add_vline(
            x=0.0,
            line_dash="dash",
            line_color="#334155",
            annotation_text="Null (0.0)",
            annotation_position="top left",
        )
        fig_placebo.update_layout(
            title=f"Randomised Residualised Price Test (Mean={placebo_res.placebo_mean:.3f}, Empirical p={placebo_res.empirical_pvalue:.4f})",
            xaxis_title="Estimated Slope under Randomised Treatment",
            yaxis_title="Frequency",
            height=320,
        )
        st.plotly_chart(fig_placebo, width="stretch")
        st.caption(
            f"Shuffling residualised price destroys the treatment-outcome link: placebo mean "
            f"= {placebo_res.placebo_mean:.4f} (SD = {placebo_res.placebo_std:.4f}), "
            f"while the observed elasticity ({placebo_res.observed_elasticity:.3f}) yields "
            f"empirical two-sided p = {placebo_res.empirical_pvalue:.4f}."
        )

    with tab3:
        st.markdown(f"#### Strategic Pricing Portfolio ({horizon_days}-Day Horizon)")
        rev_col = f"{horizon_days}d Revenue (INR)"
        lift_col = f"{horizon_days}d Profit Lift (INR)"
        lift_pct_col = f"{horizon_days}d Profit Lift (%)"

        if portfolio_df.empty:
            st.warning("No category has enough price variation and observations in this window.")
        else:
            fig_bubble = px.scatter(
                portfolio_df,
                x="Causal Elasticity",
                y="Gross Margin (%)",
                size=rev_col,
                color="Pricing Regime",
                hover_name="Category",
                text="Category",
                size_max=55,
                color_discrete_map={
                    "Inelastic (Pricing Power)": "#16a34a",
                    "Unit Elastic (Balanced)": "#f59e0b",
                    "Elastic (Volume Sensitive)": "#ef4444",
                },
                title=f"Elasticity vs. Gross Margin (Bubble Size = {horizon_days}d Revenue)",
            )
            fig_bubble.add_vline(x=-1.0, line_dash="dash", line_color="#64748b", annotation_text="Unit Elastic (ε = -1.0)")
            fig_bubble.update_traces(textposition="top center")
            fig_bubble.update_layout(height=440)
            st.plotly_chart(fig_bubble, width="stretch")

            display_cols = [
                "Category",
                "Causal Elasticity",
                "Naive Elasticity",
                "Avg Price (INR)",
                "Optimal Price (INR)",
                "Recommended Change (%)",
                lift_col,
                lift_pct_col,
                "Gross Margin (%)",
                rev_col,
                "Inelastic Trap",
                "Pricing Regime",
                "Recommended Strategy",
            ]
            if "True Elasticity" in portfolio_df.columns:
                display_cols.insert(1, "True Elasticity")

            st.dataframe(portfolio_df[display_cols], width="stretch", hide_index=True)

            st.download_button(
                label=f"Download Portfolio Recommendations CSV ({horizon_days}d)",
                data=portfolio_df[display_cols].to_csv(index=False).encode("utf-8"),
                file_name=f"pricepulse_recommendations_{horizon_days}d.csv",
                mime="text/csv",
                width="content",
            )

            if "Causal Abs Error" in portfolio_df.columns:
                naive_mae = portfolio_df["Naive Abs Error"].mean()
                causal_mae = portfolio_df["Causal Abs Error"].mean()
                reduction = ((naive_mae - causal_mae) / naive_mae) * 100.0
                st.success(
                    f"**Portfolio Validation ({cv_strategy.upper()} / {cov_type}):** Across "
                    f"{len(portfolio_df)} categories, Causal DML achieves MAE = **{causal_mae:.3f}** "
                    f"vs. **{naive_mae:.3f}** for Naive OLS — a **{reduction:.1f}% reduction in estimation bias**."
                )

    with tab4:
        d1, d2 = st.columns([1.05, 1.25])

        with d1:
            st.markdown("#### Multicollinearity Check (VIF)")
            st.dataframe(vif_df, width="stretch", hide_index=True)
            st.caption("VIF < 5 indicates low collinearity; 5–10 moderate; >10 high.")

            st.markdown("#### Econometric & Fit Diagnostics")
            diag_df = pd.DataFrame(
                [
                    {"Metric": "Observations (n)", "Value": f"{causal_res.n_obs:,}"},
                    {"Metric": "Cross-Fitting Scheme", "Value": causal_res.cv_strategy.upper()},
                    {"Metric": "Covariance Estimator", "Value": causal_res.cov_type},
                    {"Metric": "Causal R² (Full Log-Demand)", "Value": f"{causal_res.r_squared:.4f}"},
                    {"Metric": "Causal RMSE (Log-Demand)", "Value": f"{causal_res.rmse:.4f}"},
                    {"Metric": "Standard Error", "Value": f"{causal_res.std_err:.4f}"},
                    {"Metric": "Two-Sided p-value", "Value": f"{causal_res.p_value:.2e}"},
                    {"Metric": "Durbin-Watson (Autocorr.)", "Value": f"{diag_res.durbin_watson:.3f} (~2.0 = none)"},
                    {"Metric": "Jarque-Bera Normality p", "Value": f"{diag_res.jb_pvalue:.4f} (skew={diag_res.skewness:.2f})"},
                    {"Metric": "Breusch-Pagan Heterosked. p", "Value": f"{diag_res.bp_pvalue:.4f}"},
                    {"Metric": "Pricing Regime", "Value": classify_elasticity(causal_res.elasticity)[0]},
                ]
            )
            st.dataframe(diag_df, width="stretch", hide_index=True)

        with d2:
            st.markdown("#### Residual Visual Diagnostics")
            fig_rf = go.Figure()
            fig_rf.add_trace(
                go.Scatter(
                    x=diag_res.fitted,
                    y=diag_res.residuals,
                    mode="markers",
                    name="Residuals",
                    marker=dict(color="#6366f1", opacity=0.45, size=5),
                )
            )
            fig_rf.add_hline(y=0, line_dash="dash", line_color="#475569")
            fig_rf.update_layout(
                title="Residuals vs. Fitted (Log-Quantity)",
                xaxis_title="Fitted Log Quantity",
                yaxis_title="Residual (ln Q - ln Q̂)",
                height=265,
            )
            st.plotly_chart(fig_rf, width="stretch")

            qq_line_x = np.array([diag_res.qq_theoretical.min(), diag_res.qq_theoretical.max()])
            qq_line_y = diag_res.qq_intercept + diag_res.qq_slope * qq_line_x
            fig_qq = go.Figure()
            fig_qq.add_trace(
                go.Scatter(
                    x=diag_res.qq_theoretical,
                    y=diag_res.qq_ordered,
                    mode="markers",
                    name="Sample Quantiles",
                    marker=dict(color="#0ea5e9", opacity=0.55, size=5),
                )
            )
            fig_qq.add_trace(
                go.Scatter(
                    x=qq_line_x,
                    y=qq_line_y,
                    mode="lines",
                    name="Normal Reference",
                    line=dict(color="#dc2626", width=2, dash="dash"),
                )
            )
            fig_qq.update_layout(
                title=f"Normal Q-Q Plot (Excess Kurtosis = {diag_res.excess_kurtosis:.2f})",
                xaxis_title="Theoretical Quantiles",
                yaxis_title="Ordered Residuals",
                height=265,
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            )
            st.plotly_chart(fig_qq, width="stretch")

        st.markdown("#### Statistical Assumptions & Production Limitations")
        st.markdown(
            r"""
1. **Conditional Ignorability (No Unobserved Confounders):** DML removes bias from *observed* confounders (seasonality, holidays, competitor pricing, ad spend). Unrecorded shocks—such as sudden stockouts or viral campaigns driving both price and demand—can leave residual bias.
2. **Temporal Dependence & Inference:** Daily retail series can exhibit autocorrelation. Switch to **Blocked Time-Series CV** to hold out contiguous windows during cross-fitting and **HAC (Newey-West)** standard errors when Durbin-Watson drifts away from `2.0`.
3. **Local Constant-Elasticity Approximation:** The log-log specification assumes elasticity $\epsilon$ stays constant near historical prices. Extrapolating far outside past price variation breaks down, which is why the optimiser enforces strict local guardrails.
4. **Inelastic Pricing Trap ($|\epsilon| < 1$):** Under constant elasticity, if $|\epsilon| < 1$, revenue and profit increase monotonically with price. Production engines pair elasticity models with brand-trust ceilings, competitor match rules, and retention guardrails.
5. **No Cross-Category Cannibalisation (SUTVA) & Static Competition:** Categories are modelled independently assuming competitors do not react to our price shift. Validate recommendations with geo or switchback A/B price experiments before full rollout.
            """
        )


if __name__ == "__main__":
    main()
