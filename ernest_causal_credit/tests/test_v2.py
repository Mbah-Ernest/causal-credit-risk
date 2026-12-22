"""Unit tests for the revision-v2 code. Run: python -m pytest tests -q"""
import numpy as np
import pandas as pd
import pytest
from src import v2
from src.utils import load_config

cfg = load_config()
macro = pd.read_csv("data/processed/panel_unified.csv")


def make(spurious=False, seed=1, n=3000):
    w = v2.World(cfg, macro, spurious=spurious)
    noise = v2.draw_noise(w, n, np.random.default_rng(seed))
    return w, noise, v2.simulate(w, noise)


def test_same_seed_same_data():
    _, _, a = make(seed=5)
    _, _, b = make(seed=5)
    pd.testing.assert_frame_equal(a, b)


def test_zero_shock_reproduces_labels():
    w, noise, df = make()
    again = v2.simulate(w, noise, macro_raw=w.hist[noise["month"]])
    assert (again["DEFAULT"] == df["DEFAULT"]).all()


def test_counterfactual_with_own_macro_gives_zero_contribution():
    """If the reference equals each borrower's own macro values, nothing moves (spec item 2.5)."""
    w, noise, df = make()
    models = v2.fit_models(df, df["DEFAULT"].to_numpy(), w, cfg, "none", 1)
    struct = v2.fit_structural(df)
    own = df[v2.MACRO].to_numpy().T                      # reference per borrower: shape (3, n)
    cf, contrib = v2.counterfactual(df, struct, own, models["Causal logistic"])
    assert np.allclose(contrib, 0.0)
    assert np.allclose(cf[v2.CAUSAL].to_numpy(), df[v2.CAUSAL].to_numpy())


def test_credit_visibility_is_not_a_function_of_model_inputs():
    _, _, df = make()
    inputs = (df["TXN_FREQ"] > df["TXN_FREQ"].median()) & (df["BAL_VOL"] < df["BAL_VOL"].median())
    assert (inputs.astype(int) != df["credit_visible"]).mean() > 0.2      # the v1 rule would give 0.0
    assert abs(np.corrcoef(df["TXN_FREQ"], df["credit_visible"])[0, 1]) > 0.1   # but still correlated


def test_spurious_feature_has_no_arrow_into_default():
    """Changing Xs must not change P(default); changing U (its cause) must."""
    w, noise, df = make(spurious=True)
    moved = v2.simulate(w, noise, adj={"Xs": np.full(len(df), 5.0)})
    assert np.allclose(moved["p_true"], df["p_true"])
    assert abs(np.corrcoef(df["Xs"], df["DEFAULT"])[0, 1]) > 0.05          # correlated through U


def test_intercept_calibration_keeps_default_rate():
    _, _, a = make(spurious=False, n=20000)
    _, _, b = make(spurious=True, n=20000)
    assert abs(a["DEFAULT"].mean() - b["DEFAULT"].mean()) < 0.02


def test_causal_model_ignores_xs_under_adaptation():
    w, noise, df = make(spurious=True)
    models = v2.fit_models(df, df["DEFAULT"].to_numpy(), w, cfg, "none", 1)
    adj = v2.best_response(models["Causal logistic"], df, {"Xs": 1.0, "TXN_FREQ": 0.0, "BAL_VOL": 0.0, "INC_CON": 0.0}, 4.0)
    assert all((v == 0).all() for v in adj.values())
