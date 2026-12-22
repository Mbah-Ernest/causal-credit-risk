"""
run_pipeline.py — Top-level sequential pipeline runner.

Executes all 5 modules in order:
  1. Data Ingestion & Alignment
  2. SCM Synthetic Data Generation
  2b. Feature Engineering
  3. Baseline ML Models
  4. Causal Reasoning Layer
  5. Explainability & Decision Output
  + Evaluation

Usage:
    python run_pipeline.py
    python run_pipeline.py --force    # re-run all steps even if outputs exist
"""

import time
import argparse
import logging
from src.utils import load_config, get_logger

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = get_logger("pipeline")


def main(force: bool = False):
    cfg = load_config()
    if force:
        cfg["force_rerun"] = True

    t0 = time.time()
    logger.info("=" * 60)
    logger.info("Ernest Causal Credit Risk Pipeline — Starting")
    logger.info("=" * 60)

    # --- Module 1: Data Ingestion ---
    logger.info("\n[MODULE 1] Data Ingestion & Alignment")
    from src.data_ingestion import run as ingest
    macro_panel = ingest(config=cfg)

    # --- Module 2a: SCM Synthetic Data Generation ---
    logger.info("\n[MODULE 2a] SCM Synthetic Data Generation")
    from src.scm_generator import run as generate
    borrowers = generate(macro_panel=macro_panel, config=cfg)

    # --- Module 2b: Feature Engineering ---
    logger.info("\n[MODULE 2b] Feature Engineering")
    from src.feature_engineering import run as engineer
    X_train, X_test, y_train, y_test = engineer(borrowers=borrowers, config=cfg)

    # --- Module 3: Baseline ML Models ---
    logger.info("\n[MODULE 3] Baseline Machine Learning Models")
    from src.baseline_models import run as train_baselines
    models, metrics, probas = train_baselines(
        X_train=X_train, X_test=X_test,
        y_train=y_train, y_test=y_test,
        config=cfg,
    )

    # --- Module 4: Causal Reasoning Layer ---
    logger.info("\n[MODULE 4] Causal Reasoning Layer")
    from src.causal_model import run as causal_run
    causal_clf, P_causal, intervention, dowhy_results = causal_run(
        X_train=X_train, X_test=X_test,
        y_train=y_train, y_test=y_test,
        config=cfg,
    )

    # --- Module 5: Explainability & Decision Output ---
    logger.info("\n[MODULE 5] Explainability & Decision Output")
    from src.explainability import run as explain
    decisions = explain(
        X_test=X_test, y_test=y_test,
        P_causal=P_causal, config=cfg,
    )

    # --- Evaluation ---
    logger.info("\n[EVALUATION] Generating Chapter 5 evidence")
    from src.evaluation import run as evaluate
    evaluate(X_test=X_test, y_test=y_test, config=cfg)

    elapsed = time.time() - t0
    logger.info("\n" + "=" * 60)
    logger.info(f"Pipeline complete in {elapsed:.1f}s")
    logger.info("Outputs:")
    logger.info("  data/processed/synthetic_borrowers.csv")
    logger.info("  data/engineered/feature_matrix_X.csv")
    logger.info("  models/  (baseline_lr.pkl, baseline_dt.pkl, baseline_rf.pkl, causal_logistic.pkl)")
    logger.info("  outputs/results/  (metrics_comparison.csv, fairness_report.csv,")
    logger.info("                     shock_sensitivity.csv, borrower_decisions.csv,")
    logger.info("                     causal_summary.json, counterfactual_coverage.json)")
    logger.info("  outputs/figures/  (roc_curves.png, shap_beeswarm.png,")
    logger.info("                     shock_robustness.png, fairness_comparison.png)")
    logger.info("=" * 60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--force", action="store_true",
        help="Re-run all steps even if cached outputs exist."
    )
    args = parser.parse_args()
    main(force=args.force)
