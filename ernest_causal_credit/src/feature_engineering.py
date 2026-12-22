"""
Module 2b — Feature Engineering.

Loads the synthetic borrower dataset, applies StandardScaler to continuous
features, and writes the final feature matrix X and label vector y.
The train/test split indices are also saved so all downstream modules
use the identical split.
"""

import os
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import joblib
from src.utils import load_config, get_logger, ensure_dir

logger = get_logger(__name__)

FEATURE_COLS = ["TXN_FREQ", "BAL_VOL", "INC_CON", "INF", "FPI", "MPR", "DIP"]
LABEL_COL = "DEFAULT"


def run(
    borrowers: pd.DataFrame = None,
    config: dict = None,
) -> tuple:
    """
    Execute Module 2b: scale features, split data, and persist outputs.

    Returns
    -------
    X_train, X_test, y_train, y_test : pd.DataFrames/Series
    """
    cfg = config or load_config()
    data_cfg = cfg["data"]
    seed = data_cfg["random_seed"]
    test_size = 1 - data_cfg["train_test_split"]

    base = os.path.join(os.path.dirname(__file__), "..")
    eng_dir = os.path.join(base, "data", "engineered")
    models_dir = os.path.join(base, "models")
    ensure_dir(eng_dir)
    ensure_dir(models_dir)

    if borrowers is None:
        synth_path = os.path.join(base, "data", "processed", "synthetic_borrowers.csv")
        if not os.path.exists(synth_path):
            raise FileNotFoundError(
                "synthetic_borrowers.csv not found. Run scm_generator first."
            )
        borrowers = pd.read_csv(synth_path)

    X = borrowers[FEATURE_COLS].copy()
    y = borrowers[LABEL_COL].copy()
    meta = borrowers[["borrower_id", "credit_visible",
                       "INF_raw", "FPI_raw", "MPR_raw"]].copy()

    # Stratified train/test split — same split used by ALL downstream modules
    X_train, X_test, y_train, y_test, meta_train, meta_test = train_test_split(
        X, y, meta,
        test_size=test_size,
        stratify=y,
        random_state=seed,
    )

    # Fit scaler on training set only; transform both sets
    scaler = StandardScaler()
    X_train_scaled = pd.DataFrame(
        scaler.fit_transform(X_train), columns=FEATURE_COLS, index=X_train.index
    )
    X_test_scaled = pd.DataFrame(
        scaler.transform(X_test), columns=FEATURE_COLS, index=X_test.index
    )

    # Persist scaler and split indices
    joblib.dump(scaler, os.path.join(models_dir, "scaler.pkl"))
    split_info = {
        "train_indices": X_train.index.tolist(),
        "test_indices": X_test.index.tolist(),
    }
    with open(os.path.join(eng_dir, "split_indices.json"), "w") as f:
        json.dump(split_info, f)

    # Persist feature matrix and labels
    X_train_scaled.to_csv(os.path.join(eng_dir, "X_train.csv"), index=True)
    X_test_scaled.to_csv(os.path.join(eng_dir, "X_test.csv"), index=True)
    y_train.to_csv(os.path.join(eng_dir, "y_train.csv"), index=True, header=True)
    y_test.to_csv(os.path.join(eng_dir, "y_test.csv"), index=True, header=True)
    meta_train.to_csv(os.path.join(eng_dir, "meta_train.csv"), index=True)
    meta_test.to_csv(os.path.join(eng_dir, "meta_test.csv"), index=True)

    # Full unscaled matrices (needed for SHAP background + counterfactual computation)
    X.to_csv(os.path.join(eng_dir, "feature_matrix_X.csv"), index=True)
    y.to_csv(os.path.join(eng_dir, "label_vector_y.csv"), index=True, header=True)

    logger.info(
        f"Feature engineering complete. "
        f"Train: {X_train_scaled.shape}, Test: {X_test_scaled.shape} | "
        f"y_train default rate: {y_train.mean():.3f} | "
        f"y_test default rate: {y_test.mean():.3f}"
    )
    return X_train_scaled, X_test_scaled, y_train, y_test


if __name__ == "__main__":
    X_tr, X_te, y_tr, y_te = run()
    print(X_tr.describe())
