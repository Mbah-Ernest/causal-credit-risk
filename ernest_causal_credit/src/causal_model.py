"""
Module 4 — Causal Reasoning Layer.

Implements:
  - DAG specification and formal identification via DoWhy
  - Per-borrower causal probabilities via backdoor-adjusted logistic regression
  - Intervention analysis (do-calculus): P(DEFAULT | do(DIP=high)) vs do(DIP=low)
  - DoWhy refutation tests (random common cause + placebo treatment)
"""

import os
import json
import warnings
import pandas as pd
import numpy as np
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

warnings.filterwarnings("ignore")

from src.utils import load_config, get_logger, ensure_dir

logger = get_logger(__name__)

# DAG in DOT language — mirrors Section 3.8.2 of the project document exactly
DAG_STRING = """
digraph {
    INF -> DIP;
    FPI -> DIP;
    MPR -> DIP;
    INF -> BAL_VOL;
    FPI -> INC_CON;
    DIP -> DEFAULT;
    TXN_FREQ -> DEFAULT;
    BAL_VOL -> DEFAULT;
    INC_CON -> DEFAULT;
}
"""

# Variables used for backdoor adjustment (Section 3.8.4 — backdoor criterion)
ADJUSTMENT_SET = ["TXN_FREQ", "BAL_VOL", "INC_CON"]
CAUSAL_FEATURES = ["TXN_FREQ", "BAL_VOL", "INC_CON", "DIP"]


def fit_causal_model(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    config: dict,
) -> LogisticRegression:
    """
    Fit logistic regression on the backdoor adjustment set {TXN_FREQ, BAL_VOL, INC_CON, DIP}.
    This is the structural equation for DEFAULT as specified in Section 3.8.3.
    """
    seed = config["data"]["random_seed"]
    cfg_m = config["models"]
    clf = LogisticRegression(max_iter=cfg_m["lr_max_iter"], random_state=seed)
    clf.fit(X_train[CAUSAL_FEATURES], y_train)

    coef_dict = dict(zip(CAUSAL_FEATURES, clf.coef_[0].tolist()))
    coef_dict["intercept"] = float(clf.intercept_[0])
    logger.info(f"Structural equation coefficients: {coef_dict}")
    return clf, coef_dict


def identify_with_dowhy(
    train_df: pd.DataFrame,
    config: dict,
) -> dict:
    """
    Use DoWhy to formally identify the causal effect of DIP on DEFAULT.
    Confirms the backdoor criterion is satisfied.
    Returns a dict summarising the identified estimand and refutation results.
    """
    try:
        import dowhy
        from dowhy import CausalModel

        # Build the DAG as a networkx DiGraph to avoid pygraphviz/pydot dependency
        import networkx as nx
        dag_nx = nx.DiGraph()
        dag_nx.add_edges_from([
            ("INF", "DIP"), ("FPI", "DIP"), ("MPR", "DIP"),
            ("INF", "BAL_VOL"), ("FPI", "INC_CON"),
            ("DIP", "DEFAULT"), ("TXN_FREQ", "DEFAULT"),
            ("BAL_VOL", "DEFAULT"), ("INC_CON", "DEFAULT"),
        ])

        model = CausalModel(
            data=train_df,
            treatment="DIP",
            outcome="DEFAULT",
            common_causes=ADJUSTMENT_SET,
            graph=dag_nx,
        )

        identified_estimand = model.identify_effect(proceed_when_unidentifiable=True)
        logger.info(f"DoWhy identified estimand:\n{identified_estimand}")

        # Estimate using linear regression (equivalent to backdoor adjustment)
        estimate = model.estimate_effect(
            identified_estimand,
            method_name="backdoor.linear_regression",
            control_value=0,
            treatment_value=1,
        )
        logger.info(f"DoWhy ATE estimate: {estimate.value:.4f}")

        results = {
            "estimand": str(identified_estimand),
            "ate_estimate": float(estimate.value),
            "refutations": {},
        }

        # Refutation test 1: random common cause
        try:
            ref1 = model.refute_estimate(
                identified_estimand, estimate,
                method_name="random_common_cause",
                random_seed=config["data"]["random_seed"],
            )
            results["refutations"]["random_common_cause"] = {
                "new_effect": float(ref1.new_effect),
                "p_value": float(ref1.refutation_result.get("p_value", np.nan))
                if hasattr(ref1, "refutation_result") else None,
            }
            logger.info(f"Refutation (random common cause): {ref1}")
        except Exception as e:
            logger.warning(f"Refutation test 1 failed: {e}")

        # Refutation test 2: placebo treatment
        try:
            ref2 = model.refute_estimate(
                identified_estimand, estimate,
                method_name="placebo_treatment_refuter",
                placebo_type="permute",
                random_seed=config["data"]["random_seed"],
            )
            results["refutations"]["placebo_treatment"] = {
                "new_effect": float(ref2.new_effect),
            }
            logger.info(f"Refutation (placebo treatment): {ref2}")
        except Exception as e:
            logger.warning(f"Refutation test 2 failed: {e}")

        return results

    except ImportError:
        logger.warning("DoWhy not installed — skipping formal identification.")
        return {"estimand": "DoWhy unavailable", "ate_estimate": None, "refutations": {}}


def compute_intervention(
    causal_clf: LogisticRegression,
    X_test: pd.DataFrame,
) -> dict:
    """
    Intervention analysis (do-calculus):
    Compare P(DEFAULT=1 | do(DIP=high)) vs P(DEFAULT=1 | do(DIP=low)).
    """
    X_high = X_test[CAUSAL_FEATURES].copy()
    X_low  = X_test[CAUSAL_FEATURES].copy()

    X_high["DIP"] = X_test["DIP"].quantile(0.90)
    X_low["DIP"]  = X_test["DIP"].quantile(0.10)

    p_high = causal_clf.predict_proba(X_high)[:, 1].mean()
    p_low  = causal_clf.predict_proba(X_low)[:, 1].mean()
    ate = p_high - p_low

    logger.info(
        f"Intervention analysis — "
        f"P(DEFAULT|do(DIP=high))={p_high:.4f}, "
        f"P(DEFAULT|do(DIP=low))={p_low:.4f}, "
        f"ATE={ate:.4f}"
    )
    return {"p_high": p_high, "p_low": p_low, "ate": ate}


def run(
    X_train: pd.DataFrame = None,
    X_test: pd.DataFrame = None,
    y_train: pd.Series = None,
    y_test: pd.Series = None,
    config: dict = None,
) -> tuple:
    """
    Execute Module 4. Loads engineered data from disk if not supplied.
    Returns (causal_clf, P_causal, intervention_results, dowhy_results).
    """
    cfg = config or load_config()
    base = os.path.join(os.path.dirname(__file__), "..")
    eng_dir = os.path.join(base, "data", "engineered")
    models_dir = os.path.join(base, "models")
    results_dir = os.path.join(base, "outputs", "results")
    ensure_dir(models_dir)
    ensure_dir(results_dir)

    if X_train is None:
        X_train = pd.read_csv(os.path.join(eng_dir, "X_train.csv"), index_col=0)
        X_test  = pd.read_csv(os.path.join(eng_dir, "X_test.csv"),  index_col=0)
        y_train = pd.read_csv(os.path.join(eng_dir, "y_train.csv"), index_col=0).squeeze()
        y_test  = pd.read_csv(os.path.join(eng_dir, "y_test.csv"),  index_col=0).squeeze()

    # Fit causal model
    causal_clf, coef_dict = fit_causal_model(X_train, y_train, cfg)

    # Per-borrower causal probabilities on test set
    P_causal = causal_clf.predict_proba(X_test[CAUSAL_FEATURES])[:, 1]
    auc = roc_auc_score(y_test, P_causal)
    logger.info(f"Causal Logistic AUC on test set: {auc:.4f}")

    # DoWhy formal identification
    train_df = X_train.copy()
    train_df["DEFAULT"] = y_train.values
    dowhy_results = identify_with_dowhy(train_df, cfg)

    # Intervention analysis
    intervention = compute_intervention(causal_clf, X_test)

    # Persist
    joblib.dump(causal_clf, os.path.join(models_dir, "causal_logistic.pkl"))

    causal_summary = {
        "structural_coefficients": coef_dict,
        "test_auc": auc,
        "intervention": intervention,
        "dowhy": dowhy_results,
    }
    with open(os.path.join(results_dir, "causal_summary.json"), "w") as f:
        json.dump(causal_summary, f, indent=2, default=str)

    logger.info("Saved causal_logistic.pkl and causal_summary.json")
    return causal_clf, P_causal, intervention, dowhy_results


if __name__ == "__main__":
    clf, P_causal, intervention, dowhy = run()
    print("Intervention:", intervention)
