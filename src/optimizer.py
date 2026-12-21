"""Profit-maximisation and price-scenario simulation engine."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar


@dataclass
class ScenarioMetrics:
    price: float
    price_change_pct: float
    daily_quantity: float
    monthly_quantity: float
    monthly_revenue: float
    monthly_profit: float
    gross_margin_pct: float


@dataclass
class OptimizationResult:
    current: ScenarioMetrics
    optimal: ScenarioMetrics
    profit_lift_inr: float
    profit_lift_pct: float
    revenue_lift_inr: float
    revenue_lift_pct: float
    min_bound_price: float
    max_bound_price: float
    hit_upper_bound: bool
    hit_lower_bound: bool
    is_inelastic_trap: bool
    cost_floor_exceeds_max_bound: bool = False


def predict_demand(
    price: float,
    base_price: float,
    base_qty: float,
    elasticity: float,
) -> float:
    """Constant-elasticity demand function: Q(P) = Q0 * (P / P0)^e."""
    if price <= 0 or base_price <= 0 or base_qty <= 0:
        return 0.0
    return float(base_qty * ((price / base_price) ** elasticity))


def compute_scenario(
    price: float,
    base_price: float,
    base_qty: float,
    unit_cogs: float,
    elasticity: float,
    horizon_days: int = 30,
) -> ScenarioMetrics:
    """Compute volume, revenue, net profit, and margin at a candidate price."""
    daily_q = predict_demand(price, base_price, base_qty, elasticity)
    horizon_q = daily_q * horizon_days
    horizon_rev = price * horizon_q
    horizon_profit = (price - unit_cogs) * horizon_q
    margin_pct = ((price - unit_cogs) / price) * 100.0 if price > 0 else 0.0
    pct_change = ((price - base_price) / base_price) * 100.0 if base_price > 0 else 0.0

    return ScenarioMetrics(
        price=float(price),
        price_change_pct=float(pct_change),
        daily_quantity=float(daily_q),
        monthly_quantity=float(horizon_q),
        monthly_revenue=float(horizon_rev),
        monthly_profit=float(horizon_profit),
        gross_margin_pct=float(margin_pct),
    )


def optimize_price(
    base_price: float,
    base_qty: float,
    unit_cogs: float,
    elasticity: float,
    min_pct: float = -0.30,
    max_pct: float = 0.30,
    horizon_days: int = 30,
) -> OptimizationResult:
    """Find the profit-maximising price within realistic local bounds."""
    requested_upper = base_price * (1.0 + max_pct)
    cost_floor = unit_cogs * 1.01
    cost_floor_exceeds_max = bool(cost_floor > requested_upper)

    lower = max(cost_floor, base_price * (1.0 + min_pct))
    upper = max(lower * 1.02, requested_upper)

    def neg_profit(p: float) -> float:
        q = predict_demand(p, base_price, base_qty, elasticity)
        return -((p - unit_cogs) * q * horizon_days)

    res = minimize_scalar(neg_profit, bounds=(lower, upper), method="bounded")
    opt_price = float(res.x)

    candidates = [lower, opt_price, upper]
    opt_price = min(candidates, key=neg_profit)

    current = compute_scenario(base_price, base_price, base_qty, unit_cogs, elasticity, horizon_days)
    optimal = compute_scenario(opt_price, base_price, base_qty, unit_cogs, elasticity, horizon_days)

    profit_lift = optimal.monthly_profit - current.monthly_profit
    profit_lift_pct = (
        (profit_lift / abs(current.monthly_profit)) * 100.0
        if abs(current.monthly_profit) > 1e-6
        else 0.0
    )
    rev_lift = optimal.monthly_revenue - current.monthly_revenue
    rev_lift_pct = (
        (rev_lift / abs(current.monthly_revenue)) * 100.0
        if abs(current.monthly_revenue) > 1e-6
        else 0.0
    )

    hit_upper = abs(opt_price - upper) <= max(0.01, 1e-3 * base_price)
    hit_lower = abs(opt_price - lower) <= max(0.01, 1e-3 * base_price)
    is_inelastic_trap = (elasticity > -1.0) and hit_upper

    return OptimizationResult(
        current=current,
        optimal=optimal,
        profit_lift_inr=float(profit_lift),
        profit_lift_pct=float(profit_lift_pct),
        revenue_lift_inr=float(rev_lift),
        revenue_lift_pct=float(rev_lift_pct),
        min_bound_price=float(lower),
        max_bound_price=float(upper),
        hit_upper_bound=bool(hit_upper),
        hit_lower_bound=bool(hit_lower),
        is_inelastic_trap=bool(is_inelastic_trap),
        cost_floor_exceeds_max_bound=cost_floor_exceeds_max,
    )


def generate_price_curve(
    base_price: float,
    base_qty: float,
    unit_cogs: float,
    elasticity: float,
    min_pct: float = -0.30,
    max_pct: float = 0.30,
    horizon_days: int = 30,
    n_points: int = 100,
) -> pd.DataFrame:
    """Generate a smooth price grid for plotting Revenue vs. Net Profit curves."""
    cost_floor = unit_cogs * 1.01
    lower = max(cost_floor, base_price * (1.0 + min_pct))
    upper = max(lower * 1.02, base_price * (1.0 + max_pct))
    prices = np.linspace(lower, upper, n_points)

    rows = []
    for p in prices:
        s = compute_scenario(float(p), base_price, base_qty, unit_cogs, elasticity, horizon_days)
        rows.append(
            {
                "price": s.price,
                "price_change_pct": s.price_change_pct,
                "horizon_days": int(horizon_days),
                "projected_quantity": s.monthly_quantity,
                "projected_revenue": s.monthly_revenue,
                "projected_profit": s.monthly_profit,
                "gross_margin_pct": s.gross_margin_pct,
            }
        )
    return pd.DataFrame(rows)
