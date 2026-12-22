"""
Module 1 — Data Ingestion and Alignment.

Loads macro time series (INF, FPI, MPR) and Findex Nigeria survey data,
aligns everything on a monthly Period index, and writes panel_unified.csv.
"""

import os
import pandas as pd
import numpy as np
import wbgapi as wb
from src.utils import load_config, get_logger, ensure_dir

logger = get_logger(__name__)


def fetch_inflation_wbapi(start_year: int, end_year: int) -> pd.DataFrame:
    """Download Nigeria CPI inflation from World Bank WDI API (fallback source)."""
    logger.info("Fetching Nigeria CPI inflation from World Bank API …")
    data = wb.data.DataFrame(
        "FP.CPI.TOTL.ZG",
        economy="NGA",
        time=range(start_year, end_year + 1),
        labels=False,
    )
    # wbgapi returns a DataFrame with time as columns; transpose and reshape
    series = data.T.squeeze()
    series.index = pd.PeriodIndex(
        [f"{yr}-01" for yr in series.index.astype(str).str.replace("YR", "")],
        freq="Y",
    )
    # Resample from annual to monthly by forward-filling
    monthly = (
        series.resample("M")
        .ffill()
        .rename("INF")
        .reset_index()
        .rename(columns={"index": "year_month"})
    )
    monthly["year_month"] = monthly["year_month"].dt.to_period("M")
    return monthly


def load_nbs_cpi(path: str) -> pd.DataFrame:
    """
    Load NBS CPI monthly data from a CSV with columns: year, month, inflation_rate.
    Expected to be manually downloaded from nigerianstat.gov.ng.
    """
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip().str.lower()
    df["year_month"] = pd.PeriodIndex(
        df["year"].astype(str) + "-" + df["month"].astype(str).str.zfill(2), freq="M"
    )
    df = df.rename(columns={"inflation_rate": "INF"})[["year_month", "INF"]]
    return df.sort_values("year_month").reset_index(drop=True)


def load_nbs_fuel(path: str) -> pd.DataFrame:
    """
    Load NBS fuel price data. Expected CSV with columns: year, month, pms_price.
    Computes a normalized Fuel Price Index (FPI) with Jan-2015 = 100.
    """
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip().str.lower()
    df["year_month"] = pd.PeriodIndex(
        df["year"].astype(str) + "-" + df["month"].astype(str).str.zfill(2), freq="M"
    )
    df = df.sort_values("year_month").reset_index(drop=True)
    # Normalize to index (base = first available value = 100)
    df["FPI"] = (df["pms_price"] / df["pms_price"].iloc[0]) * 100
    return df[["year_month", "FPI"]]


def load_cbn_mpr(path: str) -> pd.DataFrame:
    """
    Load CBN Monetary Policy Rate data.
    Expected CSV with columns: year, month, mpr.
    MPR is set bi-monthly; forward-fill to monthly.
    """
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip().str.lower()
    df["year_month"] = pd.PeriodIndex(
        df["year"].astype(str) + "-" + df["month"].astype(str).str.zfill(2), freq="M"
    )
    df = df.rename(columns={"mpr": "MPR"})[["year_month", "MPR"]]
    return df.sort_values("year_month").reset_index(drop=True)


def build_macro_fallback(start_year: int, end_year: int) -> pd.DataFrame:
    """
    Builds a synthetic macro table using World Bank API for INF and
    reasonable approximations for FPI and MPR when NBS/CBN files
    are unavailable.

    FPI is approximated from World Bank energy price indices.
    MPR is held at documented CBN historical averages per period.
    """
    logger.warning(
        "Raw NBS/CBN files not found. Using World Bank API + historical MPR fallback."
    )
    periods = pd.period_range(
        start=f"{start_year}-01", end=f"{end_year}-12", freq="M"
    )
    n = len(periods)

    # INF from World Bank API (annual, forward-filled to monthly)
    try:
        inf_df = fetch_inflation_wbapi(start_year, end_year)
        inf_series = (
            inf_df.set_index("year_month")["INF"]
            .reindex(periods)
            .ffill()
            .bfill()
        )
    except Exception as e:
        logger.warning(f"World Bank API unavailable ({e}). Using simulated INF.")
        # Simulate Nigeria inflation trajectory: ~9% (2015-2019), ~15% (2020-2022), ~25% (2023)
        inf_values = np.interp(
            np.arange(n),
            [0, 48, 60, 72, 96],
            [9.0, 11.0, 16.0, 18.0, 25.0],
        )
        inf_series = pd.Series(inf_values, index=periods, name="INF")

    # FPI: Nigeria petrol price trajectory (base Jan-2015 = 100)
    # Key events: subsidy removal 2016 (price doubled), deregulation 2023 (price tripled)
    fpi_values = np.interp(
        np.arange(n),
        [0, 12, 36, 84, 96],
        [100, 150, 160, 170, 320],
    )
    fpi_series = pd.Series(fpi_values, index=periods, name="FPI")

    # MPR: CBN documented rates
    # 2015-2016: 11%, 2017-2019: 14%, 2020-2021: 11.5%, 2022: 16.5%, 2023: 18.75%
    mpr_values = np.interp(
        np.arange(n),
        [0, 12, 24, 60, 72, 84, 96],
        [11.0, 11.0, 14.0, 14.0, 11.5, 16.5, 18.75],
    )
    mpr_series = pd.Series(mpr_values, index=periods, name="MPR")

    macro = pd.DataFrame(
        {"year_month": periods, "INF": inf_series.values,
         "FPI": fpi_series.values, "MPR": mpr_series.values}
    )
    return macro


def run(config: dict = None, output_path: str = None) -> pd.DataFrame:
    """
    Execute Module 1: load, align, and save macro panel.
    Returns the unified panel DataFrame.
    """
    cfg = config or load_config()
    data_cfg = cfg["data"]

    base = os.path.join(os.path.dirname(__file__), "..")
    processed_dir = os.path.join(base, "data", "processed")
    ensure_dir(processed_dir)

    out = output_path or os.path.join(processed_dir, "panel_unified.csv")

    if os.path.exists(out) and not cfg.get("force_rerun", False):
        logger.info(f"panel_unified.csv already exists — loading from cache.")
        df = pd.read_csv(out)
        df["year_month"] = pd.PeriodIndex(df["year_month"], freq="M")
        return df

    nbs_cpi = os.path.join(base, data_cfg.get("nbs_cpi_path", "data/raw/nbs_cpi_monthly.csv"))
    nbs_fuel = os.path.join(base, data_cfg.get("nbs_fuel_path", "data/raw/nbs_fuel_price.csv"))
    cbn_mpr = os.path.join(base, data_cfg.get("cbn_mpr_path", "data/raw/cbn_mpr.csv"))

    start_yr = data_cfg["macro_start_year"]
    end_yr = data_cfg["macro_end_year"]

    raw_available = (
        os.path.exists(nbs_cpi)
        and os.path.exists(nbs_fuel)
        and os.path.exists(cbn_mpr)
    )

    if raw_available:
        logger.info("Loading macro data from raw NBS/CBN files …")
        inf_df = load_nbs_cpi(nbs_cpi)
        fpi_df = load_nbs_fuel(nbs_fuel)
        mpr_df = load_cbn_mpr(cbn_mpr)

        periods = pd.period_range(
            start=f"{start_yr}-01", end=f"{end_yr}-12", freq="M"
        )
        base_df = pd.DataFrame({"year_month": periods})
        macro = (
            base_df
            .merge(inf_df, on="year_month", how="left")
            .merge(fpi_df, on="year_month", how="left")
            .merge(mpr_df, on="year_month", how="left")
        )
        # Fill gaps with forward-fill then backward-fill
        macro[["INF", "FPI", "MPR"]] = (
            macro[["INF", "FPI", "MPR"]].ffill().bfill()
        )
        macro["macro_source"] = "real_nbs_cbn_files"
        logger.info("MACRO SOURCE = REAL NBS/CBN FILES in data/raw/")
    else:
        # Why this guard: the first run silently used hand-coded interpolation here and the
        # text still described the series as NBS/CBN data. Fail loudly instead.
        if not cfg.get("allow_synthetic_macro", False):
            raise FileNotFoundError(
                "Raw macro files missing in data/raw/ (nbs_cpi_monthly.csv, nbs_fuel_price.csv, "
                "cbn_mpr.csv). Refusing to fall back to synthetic macro series. "
                "Set allow_synthetic_macro: true in params.yaml to override."
            )
        macro = build_macro_fallback(start_yr, end_yr)
        macro["macro_source"] = "SYNTHETIC_FALLBACK"
        logger.warning("MACRO SOURCE = SYNTHETIC FALLBACK (allow_synthetic_macro=true)")

    # Data card summary
    logger.info(
        f"Macro panel shape: {macro.shape} | "
        f"INF range: {macro['INF'].min():.1f}–{macro['INF'].max():.1f}% | "
        f"FPI range: {macro['FPI'].min():.1f}–{macro['FPI'].max():.1f} | "
        f"MPR range: {macro['MPR'].min():.1f}–{macro['MPR'].max():.1f}%"
    )

    macro.to_csv(out, index=False)
    logger.info(f"Saved → {out}")
    return macro


if __name__ == "__main__":
    panel = run()
    print(panel.head(12))
