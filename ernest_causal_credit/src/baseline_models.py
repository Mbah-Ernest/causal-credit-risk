"""
Module 3 — Baseline Machine Learning Models.

Trains three correlation-based classifiers for comparative evaluation:
  - Logistic Regression  (interpretable linear benchmark)
  - Decision Tree        (max_depth=5, rule-based)
  - Random Forest        (100 estimators, ensemble benchmark)

Also validates on UCI German Credit as a sanity check.
"""

import os
import json
import pandas as pd
import numpy as np
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    confusion_matrix,
)
from imblearn.over_sampling import SMOTE
from ucimlrepo import fetch_ucirepo
from src.utils import load_config, get_logger, ensure_dir

logger = get_logger(__name__)


def compute_metrics(y_true, y_pred, y_prob) -> dict:
    return {
        "accuracy":  accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall":    recall_score(y_true, y_pred, zero_division=0),
        "f1":        f1_score(y_true, y_pred, zero_division=0),
        "auc_roc":   roc_auc_score(y_true, y_prob),
    }


def train_and_evaluate(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    config: dict,
) -> tuple:
    """
    Train LR, DT, RF on (X_train, y_train) with SMOTE; evaluate on (X_test, y_test).
    Returns (models dict, metrics dict, probabilities dict).
    """
    cfg_m = config["models"]
    seed = config["data"]["random_seed"]

    # SMOTE applied to training set only (not test set)
    smote = SMOTE(random_state=seed)
    X_resampled, y_resampled = smote.fit_resample(X_train, y_train)
    logger.info(
        f"After SMOTE: {X_resampled.shape[0]} training samples "
        f"(was {X_train.shape[0]})"
    )

    classifiers = {
        "Logistic Regression": LogisticRegression(
            max_iter=cfg_m["lr_max_iter"], random_state=seed
        ),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=cfg_m["dt_max_depth"], random_state=seed
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=cfg_m["rf_n_estimators"],
            max_depth=cfg_m["rf_max_depth"],
            random_state=seed,
            n_jobs=-1,
        ),
    }

    models, metrics, probas = {}, {}, {}
    for name, clf in classifiers.items():
        logger.info(f"Training {name} …")
        clf.fit(X_resampled, y_resampled)
        y_pred = clf.predict(X_test)
        y_prob = clf.predict_proba(X_test)[:, 1]
        m = compute_metrics(y_test, y_pred, y_prob)
        metrics[name] = m
        models[name] = clf
        probas[name] = y_prob
        logger.info(f"  {name}: AUC={m['auc_roc']:.4f}, Acc={m['accuracy']:.4f}")

    return models, metrics, probas


def run_uci_sanity_check(config: dict) -> dict:
    """Run LR and RF on UCI German Credit as an implementation sanity check."""
    logger.info("Running UCI German Credit sanity check …")
    seed = config["data"]["random_seed"]
    try:
        dataset = fetch_ucirepo(id=144)
        X_uci = dataset.data.features.select_dtypes(include=[np.number]).fillna(0)
        y_uci = (dataset.data.targets.iloc[:, 0] == 2).astype(int)  # 2=bad credit

        from sklearn.model_selection import train_test_split
        from sklearn.preprocessing import StandardScaler
        X_tr, X_te, y_tr, y_te = train_test_split(
            X_uci, y_uci, test_size=0.2, stratify=y_uci, random_state=seed
        )
        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_tr)
        X_te_s = scaler.transform(X_te)

        results = {}
        for name, clf in [
            ("LR_UCI", LogisticRegression(max_iter=1000, random_state=seed)),
            ("RF_UCI", RandomForestClassifier(n_estimators=100, random_state=seed)),
        ]:
            clf.fit(X_tr_s, y_tr)
            prob = clf.predict_proba(X_te_s)[:, 1]
            auc = roc_auc_score(y_te, prob)
            results[name] = auc
            # German Credit is a hard dataset; AUC ≥ 0.65 confirms pipeline is correct
            status = "PASS" if auc >= 0.65 else "FAIL"
            logger.info(f"  UCI sanity check [{status}] {name}: AUC={auc:.4f}")
        return results
    except Exception as e:
        logger.warning(f"UCI sanity check skipped: {e}")
        return {}


def run(
    X_train: pd.DataFrame = None,
    X_test: pd.DataFrame = None,
    y_train: pd.Series = None,
    y_test: pd.Series = None,
    config: dict = None,
) -> tuple:
    """
    Execute Module 3. Loads engineered data from disk if not supplied.
    Returns (models, metrics, probabilities).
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

    models, metrics, probas = train_and_evaluate(
        X_train, X_test, y_train, y_test, cfg
    )

    # Persist models
    name_map = {
        "Logistic Regression": "baseline_lr.pkl",
        "Decision Tree": "baseline_dt.pkl",
        "Random Forest": "baseline_rf.pkl",
    }
    for name, model in models.items():
        joblib.dump(model, os.path.join(models_dir, name_map[name]))
        logger.info(f"Saved {name_map[name]}")

    # UCI sanity check
    uci_results = run_uci_sanity_check(cfg)

    # Save metrics table
    rows = []
    for name, m in metrics.items():
        rows.append({"Model": name, **{k: round(v, 4) for k, v in m.items()}})
    metrics_df = pd.DataFrame(rows)
    metrics_df.to_csv(
        os.path.join(results_dir, "metrics_baseline.csv"), index=False
    )
    logger.info("Saved metrics_baseline.csv")

    return models, metrics, probas


if __name__ == "__main__":
    models, metrics, _ = run()
    import json
    print(json.dumps(metrics, indent=2))
