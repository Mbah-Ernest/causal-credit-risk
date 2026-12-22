"""
Module 5 — Explainability and Decision Output.

Implements:
  - SHAP TreeExplainer on Random Forest (global + per-borrower attribution)
  - 9-step counterfactual procedure from Section 3.11 of the project document
  - Template-filled explanation string for each borrower
  - borrower_decisions.csv output
"""

import os
import warnings
import numpy as np
import pandas as pd
import joblib
import shap
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

from src.utils import load_config, get_logger, ensure_dir

logger = get_logger(__name__)

CAUSAL_FEATURES = ["TXN_FREQ", "BAL_VOL", "INC_CON", "DIP"]
FEATURE_COLS = ["TXN_FREQ", "BAL_VOL", "INC_CON", "INF", "FPI", "MPR", "DIP"]


def compute_shap_values(
    rf_model,
    X_test: pd.DataFrame,
    figures_dir: str,
    background_n: int = 100,
) -> np.ndarray:
    """
    Compute SHAP values using TreeExplainer on the pre-SMOTE test set.
    Saves beeswarm (global) and one force plot (individual borrower).
    Returns shap_values array for class=1 (P(DEFAULT=1)).
    """
    logger.info("Computing SHAP values …")

    # Use a subsample for background to speed up computation
    bg = shap.sample(X_test, min(background_n, len(X_test)))
    explainer = shap.TreeExplainer(rf_model, data=bg)
    shap_vals = explainer.shap_values(X_test, check_additivity=False)

    # Normalise to class-1 (DEFAULT=1) SHAP values regardless of SHAP API version.
    # Old API: list of [class0_vals, class1_vals], each shape (n_samples, n_features)
    # New API: 3D ndarray of shape (n_samples, n_features, n_classes)
    ev = explainer.expected_value
    if isinstance(shap_vals, list):
        sv_default = shap_vals[1]                      # shape (n_samples, n_features)
        ev_default = ev[1] if hasattr(ev, "__len__") else ev
    elif hasattr(shap_vals, "ndim") and shap_vals.ndim == 3:
        sv_default = shap_vals[:, :, 1]               # shape (n_samples, n_features)
        ev_default = ev[1] if hasattr(ev, "__len__") else ev
    else:
        sv_default = shap_vals
        ev_default = ev

    # Global beeswarm plot
    plt.figure(figsize=(10, 6))
    shap.summary_plot(sv_default, X_test, show=False, max_display=7)
    plt.tight_layout()
    beeswarm_path = os.path.join(figures_dir, "shap_beeswarm.png")
    plt.savefig(beeswarm_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved SHAP beeswarm → {beeswarm_path}")

    # Individual borrower waterfall plot (borrower 0) — sv_default[0] is now 1D (n_features,)
    try:
        expl_obj = shap.Explanation(
            values=sv_default[0],           # 1D array, shape (n_features,)
            base_values=float(ev_default),
            data=X_test.iloc[0].values,
            feature_names=list(X_test.columns),
        )
        plt.figure(figsize=(9, 5))
        shap.plots.waterfall(expl_obj, show=False)
        plt.tight_layout()
        waterfall_path = os.path.join(figures_dir, "shap_waterfall_borrower0.png")
        plt.savefig(waterfall_path, dpi=150, bbox_inches="tight")
        plt.close()
        logger.info(f"Saved SHAP waterfall → {waterfall_path}")
    except Exception as e:
        logger.warning(f"SHAP waterfall plot skipped: {e}")

    return sv_default, ev_default


def compute_counterfactual(
    borrower_row: pd.Series,
    causal_clf,
    P_causal_i: float,
    config: dict,
    X_full: pd.DataFrame,
) -> dict:
    """
    9-step counterfactual procedure from Section 3.11.
    Returns dict with counterfactual_risk, shock_contribution, macro_shock_flag.
    """
    scm = config["scm_coefficients"]
    pct = config["explainability"]["counterfactual_macro_percentile"] / 100.0
    threshold = config["explainability"]["shock_flag_threshold"]

    # Step 2: Baseline macro values (5th percentile = low-shock conditions)
    INF_base = X_full["INF"].quantile(pct)
    FPI_base = X_full["FPI"].quantile(pct)
    MPR_base = X_full["MPR"].quantile(pct)

    # Step 3: Counterfactual DIP
    DIP_cf = (
        scm["alpha_1"] * INF_base
        + scm["alpha_2"] * FPI_base
        + scm["alpha_3"] * MPR_base
    )

    # Step 4: Counterfactual BAL_VOL
    BAL_VOL_cf = scm["beta_1"] * INF_base

    # Step 5: Counterfactual INC_CON (negative: higher FPI → lower INC_CON)
    INC_CON_cf = -scm["beta_2"] * FPI_base

    # Step 6: Construct counterfactual feature vector
    x_cf = pd.DataFrame([{
        "TXN_FREQ": borrower_row["TXN_FREQ"],
        "BAL_VOL":  BAL_VOL_cf,
        "INC_CON":  INC_CON_cf,
        "DIP":      DIP_cf,
    }])

    # Step 7: Counterfactual default probability
    P_cf = float(causal_clf.predict_proba(x_cf)[0, 1])

    # Step 8: Shock attribution
    shock_contribution = P_causal_i - P_cf

    # Step 9: Flag
    macro_shock_flag = bool(shock_contribution > threshold)

    return {
        "counterfactual_risk": round(P_cf, 4),
        "shock_contribution":  round(shock_contribution, 4),
        "macro_shock_flag":    macro_shock_flag,
    }


def build_explanation(
    top_feature: str,
    top_shap: float,
    risk_score: float,
    cf_risk: float,
    decision: str,
) -> str:
    if decision == "Decline":
        return (
            f"Your application was declined primarily due to {top_feature} "
            f"(SHAP = {top_shap:+.3f}). Under stable economic conditions your estimated "
            f"risk would be {cf_risk:.2f} rather than {risk_score:.2f}, indicating that "
            f"external economic pressure is a significant contributing factor."
        )
    else:
        return (
            f"Your application was approved. Your credit risk score is {risk_score:.2f}. "
            f"The most influential factor was {top_feature} (SHAP = {top_shap:+.3f})."
        )


def run(
    X_test: pd.DataFrame = None,
    y_test: pd.Series = None,
    P_causal: np.ndarray = None,
    config: dict = None,
) -> pd.DataFrame:
    """
    Execute Module 5. Loads models and data from disk if not supplied.
    Returns borrower_decisions DataFrame.
    """
    cfg = config or load_config()
    base = os.path.join(os.path.dirname(__file__), "..")
    eng_dir     = os.path.join(base, "data", "engineered")
    models_dir  = os.path.join(base, "models")
    figures_dir = os.path.join(base, "outputs", "figures")
    results_dir = os.path.join(base, "outputs", "results")
    ensure_dir(figures_dir)
    ensure_dir(results_dir)

    if X_test is None:
        X_test  = pd.read_csv(os.path.join(eng_dir, "X_test.csv"), index_col=0)
        y_test  = pd.read_csv(os.path.join(eng_dir, "y_test.csv"), index_col=0).squeeze()

    X_full = pd.read_csv(os.path.join(eng_dir, "feature_matrix_X.csv"), index_col=0)
    meta_test = pd.read_csv(os.path.join(eng_dir, "meta_test.csv"), index_col=0)

    rf_model    = joblib.load(os.path.join(models_dir, "baseline_rf.pkl"))
    causal_clf  = joblib.load(os.path.join(models_dir, "causal_logistic.pkl"))

    from src.causal_model import CAUSAL_FEATURES
    if P_causal is None:
        P_causal = causal_clf.predict_proba(X_test[CAUSAL_FEATURES])[:, 1]

    # SHAP values (on original pre-SMOTE test features for reliability)
    shap_values, expected_value = compute_shap_values(
        rf_model, X_test, figures_dir,
        background_n=cfg["explainability"]["shap_background_samples"],
    )

    # Per-borrower output
    threshold = 0.5
    records = []
    for i in range(len(X_test)):
        row = X_test.iloc[i]
        risk_score = float(P_causal[i])
        decision = "Approve" if risk_score < threshold else "Decline"

        # Top SHAP feature — ensure sv row is 1D regardless of SHAP API version
        sv_row = np.array(shap_values[i]).flatten()[:len(FEATURE_COLS)]
        top_idx = int(np.argmax(np.abs(sv_row)))
        top_feature = FEATURE_COLS[top_idx]
        top_shap_val = float(sv_row[top_idx])

        # Counterfactual
        cf = compute_counterfactual(row, causal_clf, risk_score, cfg, X_full)

        explanation = build_explanation(
            top_feature, top_shap_val, risk_score,
            cf["counterfactual_risk"], decision
        )

        records.append({
            "borrower_id":        meta_test.iloc[i]["borrower_id"] if "borrower_id" in meta_test.columns else i,
            "credit_visible":     meta_test.iloc[i]["credit_visible"] if "credit_visible" in meta_test.columns else np.nan,
            "actual_default":     int(y_test.iloc[i]),
            "risk_score":         round(risk_score, 4),
            "decision":           decision,
            "top_shap_feature":   top_feature,
            "shap_value":         round(top_shap_val, 4),
            "counterfactual_risk":cf["counterfactual_risk"],
            "shock_contribution": cf["shock_contribution"],
            "macro_shock_flag":   cf["macro_shock_flag"],
            "explanation_text":   explanation,
        })

    decisions_df = pd.DataFrame(records)
    out_path = os.path.join(results_dir, "borrower_decisions.csv")
    decisions_df.to_csv(out_path, index=False)
    logger.info(f"Saved {len(decisions_df)} borrower decisions → {out_path}")

    # Summary statistics
    declined = decisions_df[decisions_df["decision"] == "Decline"]
    shock_pct = declined["macro_shock_flag"].mean() * 100
    logger.info(
        f"Decline rate: {(decisions_df['decision']=='Decline').mean():.1%} | "
        f"Macro-shock-flagged among declined: {shock_pct:.1f}%"
    )
    return decisions_df


if __name__ == "__main__":
    df = run()
    print(df.head())
    print("\nShock flag distribution among declined:")
    print(df[df["decision"]=="Decline"]["macro_shock_flag"].value_counts())
