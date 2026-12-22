"""
v2 experiment library (revision-v2).

Why this module exists: the v1 pipeline caches CSVs, trains on one seed, and its stress test
overrides inputs instead of regenerating outcomes. v2 needs to (a) rerun everything over many seeds,
(b) regenerate outcomes under shocks while keeping each borrower's own noise, (c) add a hidden
variable U with a spurious feature Xs, and (d) model strategic adaptation. All of that needs the
generator to be a pure function of (noise draws, macro values), so that is how it is written here.

Everything is in memory; nothing here reads or writes the v1 caches.
"""

import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.optimize import brentq
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (roc_auc_score, accuracy_score, precision_score, recall_score,
                             f1_score, cohen_kappa_score, log_loss)
from imblearn.over_sampling import SMOTE

CAUSAL = ["TXN_FREQ", "BAL_VOL", "INC_CON", "DIP"]
ALL = ["TXN_FREQ", "BAL_VOL", "INC_CON", "INF", "FPI", "MPR", "DIP"]
MACRO = ["INF", "FPI", "MPR"]


# ----------------------------------------------------------------------------- world / generator
class World:
    """The structural causal model plus the macro history it draws from."""

    def __init__(self, cfg, macro_panel, spurious=False):
        self.scm = cfg["scm_coefficients"]
        self.v2 = cfg["v2"]
        self.hist = macro_panel[MACRO].to_numpy(float)          # 108 x 3, raw units
        self.mu, self.sd = self.hist.mean(0), self.hist.std(0)   # fixed reference for z-scores
        self.lam = self.scm["txn_freq_lambda"]
        self.spurious = spurious
        self.g0 = self.scm["gamma_0"]
        if spurious:
            self.g0 = self._calibrate_intercept()

    def z(self, raw):
        return (raw - self.mu) / self.sd

    def _calibrate_intercept(self):
        """Keep the default rate equal to the no-U world so the experiments are comparable."""
        noise = draw_noise(self, 40000, np.random.default_rng(12345))
        base = World.__new__(World)
        base.__dict__.update(self.__dict__)
        base.spurious, base.g0 = False, self.scm["gamma_0"]
        target = simulate(base, noise)["p_true"].mean()
        lin = simulate(self, noise, intercept=0.0)["logit"].to_numpy()
        return brentq(lambda g: expit(g + lin).mean() - target, -6, 3)


def draw_noise(world, n, rng):
    """All randomness for n borrowers. Reusing it with changed macro values is how a shock
    is applied to the *same* borrowers (abduction: keep their own noise)."""
    s = world.scm["noise_scale"]
    return {
        "month": rng.integers(0, len(world.hist), n),
        "e_dip": rng.normal(0, s, n), "e_bal": rng.normal(0, s, n), "e_inc": rng.normal(0, s, n),
        "txn": rng.poisson(world.lam, n).astype(float),
        "u": rng.uniform(size=n),                 # decides DEFAULT given p
        "U": rng.normal(size=n),                  # hidden socioeconomic status
        "e_xs": rng.normal(size=n),
        "u_cv": rng.uniform(size=n),              # decides the credit-history indicator
    }


def take(noise, idx):
    return {k: v[idx] for k, v in noise.items()}


def simulate(world, noise, macro_raw=None, rho=None, adj=None, intercept=None):
    """Structural equations. macro_raw overrides each borrower's macro values (a shock);
    rho sets the U->Xs strength; adj adds manipulations to TXN/BAL/INC/Xs (strategic response)."""
    a, sc = world.scm, world.scm
    n = len(noise["txn"])
    raw = world.hist[noise["month"]] if macro_raw is None else macro_raw
    z = world.z(raw)
    DIP = sc["alpha_1"] * z[:, 0] + sc["alpha_2"] * z[:, 1] + sc["alpha_3"] * z[:, 2] + noise["e_dip"]
    BAL = sc["beta_1"] * z[:, 0] + noise["e_bal"]
    INC = -sc["beta_2"] * z[:, 1] + noise["e_inc"]
    TXN = noise["txn"].copy()
    adj = adj or {}
    TXN = TXN + adj.get("TXN_FREQ", 0.0)
    BAL = BAL + adj.get("BAL_VOL", 0.0)
    INC = INC + adj.get("INC_CON", 0.0)
    Lz = (TXN - world.lam) / np.sqrt(world.lam)             # fixed standardisation of the count
    logit = (sc["gamma_1"] * Lz + sc["gamma_2"] * BAL + sc["gamma_3"] * INC + sc["gamma_4"] * DIP)
    if world.spurious:
        logit = logit + world.v2["spurious"]["gamma_u"] * noise["U"]
    g0 = world.g0 if intercept is None else intercept
    logit = logit + g0
    p = expit(logit)
    df = pd.DataFrame({"TXN_FREQ": TXN, "BAL_VOL": BAL, "INC_CON": INC, "DIP": DIP,
                       "INF": z[:, 0], "FPI": z[:, 1], "MPR": z[:, 2]})
    if world.spurious:
        r = world.v2["spurious"]["rho"] if rho is None else rho
        df["Xs"] = r * noise["U"] + np.sqrt(1 - r ** 2) * noise["e_xs"] + adj.get("Xs", 0.0)
    cv = world.v2["credit_history"]
    df["credit_visible"] = (noise["u_cv"] < expit(cv["intercept"] + cv["slope_txn"] * Lz)).astype(int)
    df["logit"], df["p_true"] = logit, p
    df["DEFAULT"] = (noise["u"] < p).astype(int)
    return df


def feature_sets(world):
    full = ALL + (["Xs"] if world.spurious else [])
    return {"full": full, "causal": CAUSAL}


# ----------------------------------------------------------------------------- models
class Fitted:
    """A scaler + estimator bound to a column list."""

    def __init__(self, est, scaler, cols):
        self.est, self.scaler, self.cols = est, scaler, cols

    def proba(self, df):
        return self.est.predict_proba(self.scaler.transform(df[self.cols].to_numpy()))[:, 1]

    def logit(self, df):
        return self.est.decision_function(self.scaler.transform(df[self.cols].to_numpy()))


def _fit(est, cols, df, y, resampling, seed):
    sc = StandardScaler().fit(df[cols].to_numpy())
    X = sc.transform(df[cols].to_numpy())
    if resampling == "smote":
        X, y = SMOTE(random_state=seed).fit_resample(X, y)
    est.fit(X, y)
    return Fitted(est, sc, cols)


def fit_models(df, y, world, cfg, resampling, seed):
    """Same training procedure for every model (the v1 bug was SMOTE for baselines only)."""
    m, fs = cfg["models"], feature_sets(world)
    return {
        "LR (all features)": _fit(LogisticRegression(max_iter=m["lr_max_iter"]), fs["full"], df, y, resampling, seed),
        "Decision tree": _fit(DecisionTreeClassifier(max_depth=m["dt_max_depth"], random_state=seed), fs["full"], df, y, resampling, seed),
        "Random forest": _fit(RandomForestClassifier(n_estimators=m["rf_n_estimators"], max_depth=m["rf_max_depth"], random_state=seed, n_jobs=-1), fs["full"], df, y, resampling, seed),
        "Causal logistic": _fit(LogisticRegression(max_iter=m["lr_max_iter"]), fs["causal"], df, y, resampling, seed),
    }


# ----------------------------------------------------------------------------- metrics
def metrics(y, p, thr=0.5):
    yhat = (p >= thr).astype(int)
    return {
        "AUC": roc_auc_score(y, p), "Accuracy": accuracy_score(y, yhat),
        "Precision": precision_score(y, yhat, zero_division=0), "Recall": recall_score(y, yhat),
        "F1": f1_score(y, yhat), "Kappa": cohen_kappa_score(y, yhat),
        "LogLoss": log_loss(y, np.clip(p, 1e-6, 1 - 1e-6)), "DeclineRate": yhat.mean(),
    }


def fairness(y, p, g, thr=0.5):
    """Group metrics. g=1 is credit-visible. 'decline' = predicted default."""
    yhat = (p >= thr).astype(int)
    out = {}
    for name, m in (("vis", g == 1), ("inv", g == 0)):
        yy, hh, pp = y[m], yhat[m], p[m]
        out[f"decline_{name}"] = hh.mean()
        out[f"true_default_{name}"] = yy.mean()
        out[f"TPR_{name}"] = hh[yy == 1].mean() if (yy == 1).any() else np.nan
        out[f"FPR_{name}"] = hh[yy == 0].mean() if (yy == 0).any() else np.nan
        out[f"calib_gap_{name}"] = pp.mean() - yy.mean()       # mean predicted - observed
    out["decline_gap"] = abs(out["decline_inv"] - out["decline_vis"])
    out["decline_ratio"] = out["decline_inv"] / max(out["decline_vis"], 1e-9)
    out["approval_ratio"] = (1 - out["decline_inv"]) / max(1 - out["decline_vis"], 1e-9)  # 4/5 rule
    out["TPR_gap"] = abs(out["TPR_inv"] - out["TPR_vis"])
    out["FPR_gap"] = abs(out["FPR_inv"] - out["FPR_vis"])
    return out


# ----------------------------------------------------------------------------- shocks
def macro_scenarios(world, noise, rng):
    """Raw macro values per borrower for each shock scenario. Outcomes are regenerated from them."""
    base = world.hist[noise["month"]]
    n, sd = len(base), world.sd
    pct = lambda q: np.tile(np.percentile(world.hist, q, axis=0), (n, 1))
    k = rng.uniform(0, 3, size=(n, 1))                       # heterogeneous: each borrower differs
    return {
        "baseline": base,
        "uniform +1 SD (all three)": base + sd,
        "uniform +2 SD (all three)": base + 2 * sd,
        "fuel price only +2 SD": base + np.array([0, 2, 0]) * sd,
        "heterogeneous 0-3 SD": base + k * sd,
        "all at 75th percentile": pct(75),
        "all at 95th percentile": pct(95),
    }


# ----------------------------------------------------------------------------- counterfactual
def fit_structural(df):
    """Estimate the macro -> DIP/BAL_VOL/INC_CON mechanisms by OLS (what a lender could do)."""
    def ols(y, Xc):
        X = np.column_stack([np.ones(len(df))] + [df[c] for c in Xc])
        return np.linalg.lstsq(X, y, rcond=None)[0][1:]
    return {"DIP": ols(df["DIP"], MACRO), "BAL_VOL": ols(df["BAL_VOL"], ["INF"]),
            "INC_CON": ols(df["INC_CON"], ["FPI"])}


def counterfactual(df, struct, ref_z, causal_model):
    """Abduction-action-prediction: keep each borrower's own residual, move only the macro inputs
    to ref_z (z-scores), propagate through the estimated mechanisms, predict with the decision model."""
    cf = df.copy()
    d = {c: ref_z[i] - df[c].to_numpy() for i, c in enumerate(MACRO)}
    cf["DIP"] = df["DIP"] + sum(struct["DIP"][i] * d[c] for i, c in enumerate(MACRO))
    cf["BAL_VOL"] = df["BAL_VOL"] + struct["BAL_VOL"][0] * d["INF"]
    cf["INC_CON"] = df["INC_CON"] + struct["INC_CON"][0] * d["FPI"]
    return cf, causal_model.proba(df) - causal_model.proba(cf)


# ----------------------------------------------------------------------------- strategic response
def best_response(model, df, costs, benefit):
    """Each declined applicant makes the cheapest single-feature change that gets them approved,
    if its quadratic cost (delta_sd^2 / (2*c)) is below the benefit (Gois et al. 2026, Sec. 3 / App. D).
    Returns additive changes in raw units. Features with cost weight 0 cannot be changed."""
    logit = model.logit(df)
    declined = logit >= 0
    coef, scale = model.est.coef_[0], model.scaler.scale_
    best_cost = np.full(len(df), np.inf)
    adj = {c: np.zeros(len(df)) for c in costs}
    for c, cw in costs.items():
        if c not in model.cols or cw <= 0:
            continue
        j = model.cols.index(c)
        if abs(coef[j]) < 1e-9:
            continue
        step_sd = (logit + 1e-6) / abs(coef[j])               # SD units needed to reach logit < 0
        cost = step_sd ** 2 / (2 * cw)
        use = declined & (cost <= benefit) & (cost < best_cost)
        for k in adj:
            adj[k][use] = 0.0
        adj[c][use] = -np.sign(coef[j]) * step_sd[use] * scale[j]
        best_cost[use] = cost[use]
    return adj
