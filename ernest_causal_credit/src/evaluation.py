"""
Evaluation Module — Chapter 5 evidence generation.

Produces:
  1. Full model comparison table (Accuracy, Precision, Recall, F1, AUC-ROC)
  2. Fairness report: disparate impact Δ by credit_visible group
  3. Shock robustness: AUC-ROC at baseline / moderate / severe macro conditions
  4. Counterfactual coverage: % declined with macro_shock_flag=True
  5. Refutation test summary table
"""

import os
import json
import warnings
import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import roc_auc_score, accuracy_score, roc_curve

warnings.filterwarnings("ignore")

from src.utils import load_config, get_logger, ensure_dir
from src.causal_model import CAUSAL_FEATURES

logger = get_logger(__name__)


def compute_fairness_delta(
    y_test: pd.Series,
    y_prob: np.ndarray,
    credit_visible: pd.Series,
    threshold: float = 0.5,
) -> dict:
    """Compute disparate impact Δ = |P(decline|visible) − P(decline|invisible)|."""
    visible_mask   = credit_visible == 1
    invisible_mask = credit_visible == 0

    p_decline_v = (y_prob[visible_mask]   >= threshold).mean()
    p_decline_i = (y_prob[invisible_mask] >= threshold).mean()
    delta = abs(p_decline_v - p_decline_i)

    return {
        "p_decline_visible":   round(float(p_decline_v), 4),
        "p_decline_invisible": round(float(p_decline_i), 4),
        "delta":               round(float(delta), 4),
    }


def shock_auc(
    model,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    macro_panel: pd.DataFrame,
    scenario_pct: float,
    use_causal_features: bool,
) -> float:
    """
    Override macro variables in X_test to a given percentile level,
    then compute AUC-ROC. Simulates economic shock scenarios.
    """
    X_shock = X_test.copy()
    for col in ["INF", "FPI", "MPR"]:
        if col in X_shock.columns:
            X_shock[col] = X_test[col].quantile(scenario_pct / 100.0)

    # Recompute DIP under shock conditions using config coefficients
    cfg = load_config()
    scm = cfg["scm_coefficients"]
    X_shock["DIP"] = (
        scm["alpha_1"] * X_shock["INF"]
        + scm["alpha_2"] * X_shock["FPI"]
        + scm["alpha_3"] * X_shock["MPR"]
    )

    features = CAUSAL_FEATURES if use_causal_features else X_shock.columns.tolist()
    feat_cols = [c for c in features if c in X_shock.columns]

    probs = model.predict_proba(X_shock[feat_cols])[:, 1]
    return roc_auc_score(y_test, probs)


def run(
    X_test: pd.DataFrame = None,
    y_test: pd.Series = None,
    baseline_metrics: dict = None,
    causal_probas: np.ndarray = None,
    config: dict = None,
) -> None:
    cfg = config or load_config()
    base = os.path.join(os.path.dirname(__file__), "..")
    eng_dir     = os.path.join(base, "data", "engineered")
    models_dir  = os.path.join(base, "models")
    results_dir = os.path.join(base, "outputs", "results")
    figures_dir = os.path.join(base, "outputs", "figures")
    ensure_dir(results_dir)
    ensure_dir(figures_dir)

    if X_test is None:
        X_test  = pd.read_csv(os.path.join(eng_dir, "X_test.csv"), index_col=0)
        y_test  = pd.read_csv(os.path.join(eng_dir, "y_test.csv"), index_col=0).squeeze()

    meta_test = pd.read_csv(os.path.join(eng_dir, "meta_test.csv"), index_col=0)
    credit_visible = meta_test["credit_visible"].values

    # Load models
    rf_model    = joblib.load(os.path.join(models_dir, "baseline_rf.pkl"))
    lr_model    = joblib.load(os.path.join(models_dir, "baseline_lr.pkl"))
    dt_model    = joblib.load(os.path.join(models_dir, "baseline_dt.pkl"))
    causal_clf  = joblib.load(os.path.join(models_dir, "causal_logistic.pkl"))

    # Load causal summary for refutation info
    causal_summary_path = os.path.join(results_dir, "causal_summary.json")
    causal_summary = {}
    if os.path.exists(causal_summary_path):
        with open(causal_summary_path) as f:
            causal_summary = json.load(f)

    # --- 1. Full metrics comparison table ---
    model_specs = [
        ("Logistic Regression", lr_model, X_test, False),
        ("Decision Tree",       dt_model, X_test, False),
        ("Random Forest",       rf_model, X_test, False),
        ("Causal Logistic",     causal_clf, X_test[CAUSAL_FEATURES], True),
    ]

    comparison_rows = []
    proba_store = {}
    for name, mdl, X_in, _ in model_specs:
        proba = mdl.predict_proba(X_in)[:, 1]
        pred  = (proba >= 0.5).astype(int)
        row = {
            "Model": name,
            "Accuracy":  round(accuracy_score(y_test, pred), 4),
            "AUC_ROC":   round(roc_auc_score(y_test, proba), 4),
        }
        comparison_rows.append(row)
        proba_store[name] = proba

    metrics_df = pd.DataFrame(comparison_rows)
    metrics_df.to_csv(os.path.join(results_dir, "metrics_comparison.csv"), index=False)
    logger.info(f"Saved metrics_comparison.csv\n{metrics_df.to_string(index=False)}")

    # --- 2. Fairness Δ report ---
    fairness_rows = []
    for name, proba in proba_store.items():
        fd = compute_fairness_delta(y_test, proba, pd.Series(credit_visible))
        fairness_rows.append({"Model": name, **fd})
    fairness_df = pd.DataFrame(fairness_rows)
    fairness_df.to_csv(os.path.join(results_dir, "fairness_report.csv"), index=False)
    logger.info(f"Saved fairness_report.csv\n{fairness_df.to_string(index=False)}")

    # --- 3. Shock robustness plot ---
    shock_cfg = cfg["evaluation"]["shock_scenarios"]
    scenarios = {
        "Baseline":  shock_cfg["baseline_percentile"],
        "Moderate":  shock_cfg["moderate_percentile"],
        "Severe":    shock_cfg["severe_percentile"],
    }

    shock_results = {"Scenario": list(scenarios.keys())}
    for name, mdl, is_causal in [
        ("Random Forest",   rf_model,   False),
        ("Causal Logistic", causal_clf, True),
    ]:
        aucs = []
        for label, pct in scenarios.items():
            try:
                auc = shock_auc(mdl, X_test, y_test,
                                macro_panel=None,
                                scenario_pct=pct,
                                use_causal_features=is_causal)
            except Exception:
                auc = np.nan
            aucs.append(round(auc, 4))
        shock_results[name] = aucs

    shock_df = pd.DataFrame(shock_results)
    shock_df.to_csv(os.path.join(results_dir, "shock_sensitivity.csv"), index=False)
    logger.info(f"Saved shock_sensitivity.csv\n{shock_df.to_string(index=False)}")

    # Shock robustness line plot
    fig, ax = plt.subplots(figsize=(7, 4))
    for col in ["Random Forest", "Causal Logistic"]:
        ax.plot(shock_df["Scenario"], shock_df[col], marker="o", label=col)
    ax.set_title("AUC-ROC Under Economic Shock Scenarios")
    ax.set_ylabel("AUC-ROC")
    ax.set_xlabel("Shock Severity")
    ax.legend()
    ax.set_ylim(0.5, 1.0)
    plt.tight_layout()
    plt.savefig(os.path.join(figures_dir, "shock_robustness.png"), dpi=150)
    plt.close()
    logger.info("Saved shock_robustness.png")

    # --- 4. Counterfactual coverage ---
    decisions_path = os.path.join(results_dir, "borrower_decisions.csv")
    if os.path.exists(decisions_path):
        dec = pd.read_csv(decisions_path)
        declined = dec[dec["decision"] == "Decline"]
        shock_pct = declined["macro_shock_flag"].mean() * 100
        coverage = {
            "total_borrowers":         len(dec),
            "declined":                len(declined),
            "decline_rate":            round(len(declined) / len(dec), 4),
            "macro_shock_flagged":     int(declined["macro_shock_flag"].sum()),
            "shock_flagged_pct_of_declined": round(shock_pct, 2),
        }
        with open(os.path.join(results_dir, "counterfactual_coverage.json"), "w") as f:
            json.dump(coverage, f, indent=2)
        logger.info(f"Counterfactual coverage: {coverage}")

    # --- 5. Refutation summary ---
    ref = causal_summary.get("dowhy", {}).get("refutations", {})
    ref_rows = []
    for test, res in ref.items():
        ref_rows.append({
            "Test": test,
            "New_Effect": res.get("new_effect", "N/A"),
            "Expected": "Near original" if "common_cause" in test else "Near zero",
        })
    if ref_rows:
        ref_df = pd.DataFrame(ref_rows)
        ref_df.to_csv(os.path.join(results_dir, "refutation_summary.csv"), index=False)
        logger.info(f"Saved refutation_summary.csv")

    # --- ROC curve comparison ---
    fig, ax = plt.subplots(figsize=(7, 5))
    for name, proba in proba_store.items():
        fpr, tpr, _ = roc_curve(y_test, proba)
        auc = roc_auc_score(y_test, proba)
        ax.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=0.8)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves — All Models")
    ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(figures_dir, "roc_curves.png"), dpi=150)
    plt.close()
    logger.info("Saved roc_curves.png")

    # --- Fairness bar chart ---
    fig, ax = plt.subplots(figsize=(8, 4))
    x = np.arange(len(fairness_df))
    w = 0.30
    ax.bar(x - w/2, fairness_df["p_decline_visible"],   w, label="Credit-Visible")
    ax.bar(x + w/2, fairness_df["p_decline_invisible"], w, label="Credit-Invisible")
    ax.set_xticks(x)
    ax.set_xticklabels(fairness_df["Model"], rotation=15, ha="right")
    ax.set_ylabel("P(Decline)")
    ax.set_title("Decline Rate by Borrower Group (Fairness)")
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(figures_dir, "fairness_comparison.png"), dpi=150)
    plt.close()
    logger.info("Saved fairness_comparison.png")

    logger.info("Evaluation complete. All outputs saved to outputs/results/ and outputs/figures/")


if __name__ == "__main__":
    run()
