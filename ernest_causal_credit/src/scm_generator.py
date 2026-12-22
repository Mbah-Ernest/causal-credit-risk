"""
Module 2a — SCM Synthetic Data Generation.

Implements the Structural Causal Model from Section 3.8 of the project document.
Generates N=5000 synthetic borrower records whose causal structure matches the
specified DAG: INF/FPI/MPR → DIP → DEFAULT, with behavioural features
TXN_FREQ, BAL_VOL, INC_CON also influencing DEFAULT.
"""

import os
import numpy as np
import pandas as pd
from scipy.special import expit  # sigmoid function
from src.utils import load_config, get_logger, set_seed, ensure_dir

logger = get_logger(__name__)


def generate(
    macro_panel: pd.DataFrame,
    config: dict = None,
    output_path: str = None,
) -> pd.DataFrame:
    """
    Generate synthetic borrower dataset from the Structural Causal Model.

    Parameters
    ----------
    macro_panel : pd.DataFrame
        Monthly macro time series with columns INF, FPI, MPR (from Module 1).
    config : dict, optional
        Full config dict. Loads from params.yaml if None.
    output_path : str, optional
        Where to save the output CSV.

    Returns
    -------
    pd.DataFrame
        Synthetic borrower records (N rows × features).
    """
    cfg = config or load_config()
    scm = cfg["scm_coefficients"]
    data_cfg = cfg["data"]
    N = data_cfg["N_borrowers"]
    seed = data_cfg["random_seed"]

    set_seed(seed)
    rng = np.random.default_rng(seed)

    base = os.path.join(os.path.dirname(__file__), "..")
    processed_dir = os.path.join(base, "data", "processed")
    ensure_dir(processed_dir)
    out = output_path or os.path.join(processed_dir, "synthetic_borrowers.csv")

    if os.path.exists(out) and not cfg.get("force_rerun", False):
        logger.info("synthetic_borrowers.csv already exists — loading from cache.")
        return pd.read_csv(out)

    # --- Step 1: Draw exogenous macro variables from empirical distributions ---
    # Each borrower is assigned macro conditions drawn from the historical series,
    # simulating that their loan was evaluated in a randomly sampled month.
    n_months = len(macro_panel)
    month_indices = rng.integers(0, n_months, size=N)

    INF = macro_panel["INF"].values[month_indices]
    FPI = macro_panel["FPI"].values[month_indices]
    MPR = macro_panel["MPR"].values[month_indices]

    # Normalise to roughly zero-mean unit-variance to keep coefficients interpretable
    INF_z = (INF - INF.mean()) / (INF.std() + 1e-8)
    FPI_z = (FPI - FPI.mean()) / (FPI.std() + 1e-8)
    MPR_z = (MPR - MPR.mean()) / (MPR.std() + 1e-8)

    noise = scm["noise_scale"]

    # --- Step 2: Structural equations (Section 3.8.3) ---

    # DIP = α₁·INF + α₂·FPI + α₃·MPR + ε_DIP
    DIP = (
        scm["alpha_1"] * INF_z
        + scm["alpha_2"] * FPI_z
        + scm["alpha_3"] * MPR_z
        + rng.normal(0, noise, N)
    )

    # BAL_VOL = β₁·INF + ε_BAL  (inflation erodes balance stability)
    BAL_VOL = scm["beta_1"] * INF_z + rng.normal(0, noise, N)

    # INC_CON = -β₂·FPI + ε_INC  (higher fuel prices → less income consistency)
    INC_CON = -scm["beta_2"] * FPI_z + rng.normal(0, noise, N)

    # TXN_FREQ ~ Poisson(λ=12) — independent of macro in the DAG
    TXN_FREQ = rng.poisson(scm["txn_freq_lambda"], N).astype(float)

    # logit[P(DEFAULT=1)] = γ₀ + γ₁·TXN_FREQ + γ₂·BAL_VOL + γ₃·INC_CON + γ₄·DIP
    # Standardise TXN_FREQ for stable logit
    TXN_FREQ_z = (TXN_FREQ - TXN_FREQ.mean()) / (TXN_FREQ.std() + 1e-8)

    logit_p = (
        scm["gamma_0"]
        + scm["gamma_1"] * TXN_FREQ_z
        + scm["gamma_2"] * BAL_VOL
        + scm["gamma_3"] * INC_CON
        + scm["gamma_4"] * DIP
    )
    p_default = expit(logit_p)
    DEFAULT = rng.binomial(1, p_default, N)

    default_rate = DEFAULT.mean()
    logger.info(f"Generated {N} borrowers. Default rate = {default_rate:.3f}")

    # Warn if class balance is outside the intended 20–40% range
    if not (0.20 <= default_rate <= 0.40):
        logger.warning(
            f"Default rate {default_rate:.3f} is outside target 0.20–0.40. "
            "Consider adjusting gamma_0 in config/params.yaml."
        )

    # --- Step 3: Add credit_visible flag (fairness grouping, Section 3.12) ---
    # credit_visible = 1 if borrower has above-median TXN_FREQ AND below-median BAL_VOL
    txn_med = np.median(TXN_FREQ)
    bal_med = np.median(BAL_VOL)
    credit_visible = ((TXN_FREQ > txn_med) & (BAL_VOL < bal_med)).astype(int)
    logger.info(
        f"credit_visible: {credit_visible.sum()} ({credit_visible.mean():.1%}) | "
        f"credit_invisible: {(1-credit_visible).sum()} ({(1-credit_visible).mean():.1%})"
    )

    # --- Step 4: Assemble DataFrame ---
    df = pd.DataFrame({
        "borrower_id": np.arange(N),
        "TXN_FREQ": TXN_FREQ,
        "BAL_VOL": BAL_VOL,
        "INC_CON": INC_CON,
        "DIP": DIP,
        "INF": INF_z,
        "FPI": FPI_z,
        "MPR": MPR_z,
        "INF_raw": INF,
        "FPI_raw": FPI,
        "MPR_raw": MPR,
        "credit_visible": credit_visible,
        "DEFAULT": DEFAULT,
    })

    df.to_csv(out, index=False)
    logger.info(f"Saved → {out}")
    return df


def run(macro_panel: pd.DataFrame = None, config: dict = None) -> pd.DataFrame:
    """Convenience wrapper: loads macro panel if not supplied, then generates."""
    from src.data_ingestion import run as ingest_run
    cfg = config or load_config()
    if macro_panel is None:
        macro_panel = ingest_run(config=cfg)
    return generate(macro_panel=macro_panel, config=cfg)


if __name__ == "__main__":
    df = run()
    print(df.describe())
    print("\nDEFAULT distribution:\n", df["DEFAULT"].value_counts())
