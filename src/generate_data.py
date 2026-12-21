"""Deterministic synthetic retail pricing dataset generator with known causal ground truth."""

from pathlib import Path
import numpy as np
import pandas as pd

CATEGORY_SPECS = {
    "Groceries": {
        "true_elasticity": -0.60,
        "base_price": 450.0,
        "unit_cogs": 335.0,
        "base_demand": 340.0,
        "festive_demand_boost": 0.45,
        "festive_price_lift": 0.14,
        "seasonality_amp": 0.12,
        "comp_cross_elasticity": 0.35,
        "ad_elasticity": 0.18,
    },
    "Beauty & Personal Care": {
        "true_elasticity": -1.15,
        "base_price": 850.0,
        "unit_cogs": 410.0,
        "base_demand": 190.0,
        "festive_demand_boost": 0.65,
        "festive_price_lift": 0.18,
        "seasonality_amp": 0.18,
        "comp_cross_elasticity": 0.45,
        "ad_elasticity": 0.25,
    },
    "Home & Kitchen": {
        "true_elasticity": -1.45,
        "base_price": 2400.0,
        "unit_cogs": 920.0,
        "base_demand": 115.0,
        "festive_demand_boost": 0.75,
        "festive_price_lift": 0.20,
        "seasonality_amp": 0.22,
        "comp_cross_elasticity": 0.50,
        "ad_elasticity": 0.28,
    },
    "Electronics": {
        "true_elasticity": -1.80,
        "base_price": 12500.0,
        "unit_cogs": 6800.0,
        "base_demand": 65.0,
        "festive_demand_boost": 0.90,
        "festive_price_lift": 0.22,
        "seasonality_amp": 0.25,
        "comp_cross_elasticity": 0.60,
        "ad_elasticity": 0.30,
    },
    "Apparel": {
        "true_elasticity": -2.20,
        "base_price": 1600.0,
        "unit_cogs": 760.0,
        "base_demand": 160.0,
        "festive_demand_boost": 0.85,
        "festive_price_lift": 0.22,
        "seasonality_amp": 0.24,
        "comp_cross_elasticity": 0.55,
        "ad_elasticity": 0.26,
    },
}

DEFAULT_DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "pricing_data.parquet"


def _festive_indicator(dates: pd.DatetimeIndex) -> np.ndarray:
    """Create realistic Indian e-commerce festive / peak demand periods."""
    festive = np.zeros(len(dates), dtype=int)
    for i, dt in enumerate(dates):
        m, d = dt.month, dt.day
        if (
            (m == 1 and 20 <= d <= 28)       # Republic Day sale peak
            or (m == 3 and 18 <= d <= 26)    # Holi period
            or (m == 8 and 10 <= d <= 18)    # Independence Day peak
            or (m == 10 and 15 <= d <= 31)   # Navratri / Diwali surge
            or (m == 11 and 1 <= d <= 12)    # Diwali / post-Diwali peak
            or (m == 12 and 20 <= d <= 31)   # Year-end peak
        ):
            festive[i] = 1
    return festive


def generate_pricing_dataset(
    start_date: str = "2024-01-01",
    end_date: str = "2025-12-31",
    seed: int = 42,
) -> pd.DataFrame:
    """Generate 2 years of daily retail pricing data with deliberate confounding."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start=start_date, end=end_date, freq="D")
    n_days = len(dates)

    day_of_year = dates.dayofyear.to_numpy()
    day_of_week = dates.dayofweek.to_numpy()
    is_weekend = (day_of_week >= 5).astype(int)
    is_festive = _festive_indicator(dates)

    season_sin = np.sin(2.0 * np.pi * day_of_year / 365.25)
    season_cos = np.cos(2.0 * np.pi * day_of_year / 365.25)

    frames = []
    for category, spec in CATEGORY_SPECS.items():
        season_signal = spec["seasonality_amp"] * (0.7 * season_sin + 0.3 * season_cos)

        log_comp_index = (
            0.10 * is_festive
            + 0.35 * season_signal
            + rng.normal(0.0, 0.05, size=n_days)
        )
        competitor_price_index = np.exp(log_comp_index)

        log_ad_spend = (
            np.log(15000.0)
            + 0.60 * is_festive
            + 0.25 * is_weekend
            + 0.50 * season_signal
            + rng.normal(0.0, 0.22, size=n_days)
        )
        ad_spend = np.exp(log_ad_spend)

        exogenous_price_shock = rng.normal(0.0, 0.085, size=n_days)
        log_price = (
            np.log(spec["base_price"])
            + spec["festive_price_lift"] * is_festive
            + 0.04 * is_weekend
            + 0.55 * season_signal
            + 0.45 * log_comp_index
            + 0.08 * (log_ad_spend - np.log(15000.0))
            + exogenous_price_shock
        )
        price = np.round(np.exp(log_price), 2)

        demand_noise = rng.normal(0.0, 0.09, size=n_days)
        log_quantity = (
            np.log(spec["base_demand"])
            + spec["true_elasticity"] * (np.log(price) - np.log(spec["base_price"]))
            + spec["festive_demand_boost"] * is_festive
            + 0.16 * is_weekend
            + 1.20 * season_signal
            + spec["comp_cross_elasticity"] * log_comp_index
            + spec["ad_elasticity"] * (log_ad_spend - np.log(15000.0))
            + demand_noise
        )
        quantity = np.maximum(1, np.round(np.exp(log_quantity)).astype(int))

        unit_cogs = np.full(n_days, spec["unit_cogs"], dtype=float)
        revenue = np.round(price * quantity, 2)
        net_profit = np.round((price - unit_cogs) * quantity, 2)

        cat_df = pd.DataFrame(
            {
                "date": dates,
                "category": category,
                "price": price,
                "quantity": quantity,
                "unit_cogs": unit_cogs,
                "revenue": revenue,
                "net_profit": net_profit,
                "competitor_price_index": np.round(competitor_price_index, 4),
                "ad_spend": np.round(ad_spend, 2),
                "is_festive": is_festive,
                "is_weekend": is_weekend,
                "day_of_week": day_of_week,
                "season_sin": np.round(season_sin, 6),
                "season_cos": np.round(season_cos, 6),
                "true_elasticity": spec["true_elasticity"],
            }
        )
        frames.append(cat_df)

    return pd.concat(frames, ignore_index=True)


def _has_parquet_engine() -> bool:
    try:
        import pyarrow  # noqa: F401
        return True
    except ImportError:
        try:
            import fastparquet  # noqa: F401
            return True
        except ImportError:
            return False


def ensure_dataset(path: Path = DEFAULT_DATA_PATH) -> pd.DataFrame:
    """Load the dataset from disk if present, otherwise generate and save it.

    Uses Parquet when pyarrow/fastparquet is available, with CSV fallback.
    """
    path = Path(path)
    csv_fallback = path.with_suffix(".csv")

    if path.exists() and _has_parquet_engine():
        return pd.read_parquet(path)
    if csv_fallback.exists():
        df_csv = pd.read_csv(csv_fallback, parse_dates=["date"])
        if len(df_csv) > 0:
            return df_csv

    path.parent.mkdir(parents=True, exist_ok=True)
    df = generate_pricing_dataset()
    if _has_parquet_engine():
        df.to_parquet(path, index=False)
    else:
        df.to_csv(csv_fallback, index=False)
    return df


if __name__ == "__main__":
    df = ensure_dataset(DEFAULT_DATA_PATH)
    print(f"Dataset ready: {len(df):,} rows across {df['category'].nunique()} categories")
    print(df.groupby("category")[["price", "quantity", "revenue", "net_profit"]].mean().round(2))
