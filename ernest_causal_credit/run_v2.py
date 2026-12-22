"""
run_v2.py - the revision experiments. Writes outputs_v2/ (raw long table, aggregates, figures)
and RESULTS_V2.md (every number in the revised text must come from there).

    python run_v2.py            # 20 seeds, takes a few minutes
    python run_v2.py --seeds 3  # quick smoke test
"""
import argparse
import json
import os
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.utils import load_config
from src import v2

OUT = "outputs_v2"
os.makedirs(OUT, exist_ok=True)
rows = []   # long format: experiment, seed, resampling, scenario, model, metric, value


def add(exp, seed, res, scen, model, d):
    for k, v in d.items():
        rows.append(dict(experiment=exp, seed=seed, resampling=res, scenario=scen, model=model,
                         metric=k, value=float(v)))


def load_macro(cfg):
    p = pd.read_csv("data/processed/panel_unified.csv")
    assert (p["macro_source"] == "real_nbs_cbn_files").all(), "macro panel is not the real NBS/CBN data"
    p["year_month"] = pd.PeriodIndex(p["year_month"], freq="M")
    return p[p["year_month"] >= pd.Period(cfg["v2"]["macro_start"], "M")].reset_index(drop=True)


def split(df, seed):
    tr, te = train_test_split(np.arange(len(df)), test_size=0.2, stratify=df["DEFAULT"], random_state=seed)
    return tr, te


def run_baseline_world(cfg, macro, seeds):
    world = v2.World(cfg, macro, spurious=False)
    N = cfg["data"]["N_borrowers"]
    keep = {}
    for seed in seeds:
        rng = np.random.default_rng(seed)
        noise = v2.draw_noise(world, N, rng)
        df = v2.simulate(world, noise)
        tr, te = split(df, seed)
        dtr, dte, ntr, nte = df.iloc[tr], df.iloc[te], v2.take(noise, tr), v2.take(noise, te)
        add("data", seed, "-", "-", "-", {"default_rate": df["DEFAULT"].mean(),
                                          "share_visible": df["credit_visible"].mean(),
                                          "true_default_visible": df[df.credit_visible == 1]["DEFAULT"].mean(),
                                          "true_default_invisible": df[df.credit_visible == 0]["DEFAULT"].mean()})
        # coefficient recovery in the generator's raw units (TXN enters the logit as (TXN-lam)/sqrt(lam))
        Xr = np.column_stack([(dtr["TXN_FREQ"] - world.lam) / np.sqrt(world.lam), dtr["BAL_VOL"], dtr["INC_CON"], dtr["DIP"]])
        raw = LogisticRegression(penalty=None, max_iter=2000).fit(Xr, dtr["DEFAULT"])
        add("coef_raw", seed, "none", "-", "-", dict(zip(["TXN_FREQ", "BAL_VOL", "INC_CON", "DIP"], raw.coef_[0]),
                                                      intercept=raw.intercept_[0]))
        for res in cfg["v2"]["resampling"]:
            models = v2.fit_models(dtr, dtr["DEFAULT"].to_numpy(), world, cfg, res, seed)
            P = {n: m.proba(dte) for n, m in models.items()}
            y, g = dte["DEFAULT"].to_numpy(), dte["credit_visible"].to_numpy()
            for n, p in P.items():
                add("performance", seed, res, "-", n, v2.metrics(y, p))
                add("fairness", seed, res, "-", n, v2.fairness(y, p, g))
            # shocks: outcomes regenerated with each borrower's own noise
            scen = v2.macro_scenarios(world, nte, np.random.default_rng(seed + 1000))
            for sname, raw_macro in scen.items():
                ds = v2.simulate(world, nte, macro_raw=raw_macro)
                for n, m in models.items():
                    d = v2.metrics(ds["DEFAULT"].to_numpy(), m.proba(ds))
                    add("shock", seed, res, sname, n, {"AUC": d["AUC"], "Accuracy": d["Accuracy"],
                                                       "LogLoss": d["LogLoss"], "prevalence": ds["DEFAULT"].mean()})
            if res == "none":
                # counterfactual: abduction-action-prediction, median reference
                struct = v2.fit_structural(dtr)
                ref = world.z(np.percentile(world.hist, cfg["v2"]["counterfactual"]["reference_percentile"], axis=0))
                cf, contrib = v2.counterfactual(dte, struct, ref, models["Causal logistic"])
                p_obs, p_cf = models["Causal logistic"].proba(dte), models["Causal logistic"].proba(cf)
                dec = p_obs >= 0.5
                flag = contrib > cfg["v2"]["counterfactual"]["flag_tau"]
                add("counterfactual", seed, res, "-", "Causal logistic", {
                    "flag_rate_declines": flag[dec].mean(), "flag_rate_approvals": flag[~dec].mean(),
                    "declines_flip_to_approve": (p_cf[dec] < 0.5).mean(), "n_declines": dec.sum()})
                if seed == seeds[0]:
                    keep.update(world=world, dtr=dtr, dte=dte, nte=nte, models=models, P=P, y=y, struct=struct, df=df, noise=noise)
    return keep


def run_effect_sizes(cfg, keep):
    """Same contrast for DoWhy, the fitted model and the true SCM (seed = first seed)."""
    world, dtr, dte, models, df = keep["world"], keep["dtr"], keep["dte"], keep["models"], keep["df"]
    out = {}
    sd_dip = dtr["DIP"].std()
    # DoWhy (backdoor linear regression, treatment DIP 0 -> 1 raw unit)
    try:
        from src.causal_model import identify_with_dowhy
        d = dtr[v2.ALL + ["DEFAULT"]].copy()
        res = identify_with_dowhy(d, cfg)
        out["dowhy_per_unit_DIP"] = res["ate_estimate"]
        out["dowhy_per_1SD_DIP"] = res["ate_estimate"] * sd_dip
        out["dowhy_refutations"] = res["refutations"]
    except Exception as e:  # pragma: no cover
        out["dowhy_error"] = str(e)
    # g-formula with the fitted causal logistic model, and the true SCM
    m, g4 = models["Causal logistic"], world.scm["gamma_4"]

    def fitted_contrast(lo, hi):
        a, b = dte.copy(), dte.copy()
        a["DIP"], b["DIP"] = lo, hi
        return m.proba(b).mean() - m.proba(a).mean()

    def true_contrast(lo, hi):
        return (np.mean(1 / (1 + np.exp(-(dte["logit"] + g4 * (hi - dte["DIP"]))))) -
                np.mean(1 / (1 + np.exp(-(dte["logit"] + g4 * (lo - dte["DIP"]))))))

    mu = dtr["DIP"].mean()
    p10, p90 = dtr["DIP"].quantile(.1), dtr["DIP"].quantile(.9)
    out.update({"sd_DIP": sd_dip, "fitted_per_1SD": fitted_contrast(mu, mu + sd_dip), "true_per_1SD": true_contrast(mu, mu + sd_dip),
                "fitted_p10_to_p90": fitted_contrast(p10, p90), "true_p10_to_p90": true_contrast(p10, p90),
                "p90_minus_p10_in_SD": (p90 - p10) / sd_dip})
    # Equation (5): macro-regime ATE, do(M = 95th pct) vs do(M = median), whole macro vector intervened
    n = len(dte)
    pct = lambda q: np.tile(np.percentile(world.hist, q, axis=0), (n, 1))
    ds, db = v2.simulate(world, keep["nte"], macro_raw=pct(95)), v2.simulate(world, keep["nte"], macro_raw=pct(50))
    out["regime_ATE_true"] = ds["p_true"].mean() - db["p_true"].mean()
    z95, z50 = world.z(np.percentile(world.hist, 95, axis=0)), world.z(np.percentile(world.hist, 50, axis=0))
    cs, _ = v2.counterfactual(dte, keep["struct"], z95, m)
    cb, _ = v2.counterfactual(dte, keep["struct"], z50, m)
    out["regime_ATE_estimated"] = m.proba(cs).mean() - m.proba(cb).mean()
    return out


def run_spurious_world(cfg, macro, seeds):
    world = v2.World(cfg, macro, spurious=True)
    N, S = cfg["data"]["N_borrowers"], cfg["v2"]["strategic"]
    for seed in seeds:
        noise = v2.draw_noise(world, N, np.random.default_rng(seed))
        df = v2.simulate(world, noise)
        tr, te = split(df, seed)
        dtr, dte, nte = df.iloc[tr], df.iloc[te], v2.take(noise, te)
        add("data", seed, "-", "spurious_world", "-", {"default_rate": df["DEFAULT"].mean(),
                                                         "corr_Xs_DEFAULT": np.corrcoef(df["Xs"], df["DEFAULT"])[0, 1]})
        models = v2.fit_models(dtr, dtr["DEFAULT"].to_numpy(), world, cfg, "none", seed)
        models = {k: v for k, v in models.items()}
        for sname, rho in [("pre-shift", None)] + [(f"rho -> {r}", r) for r in cfg["v2"]["spurious"]["shift_rho"]]:
            ds = v2.simulate(world, nte, rho=rho)
            for n, m in models.items():
                d = v2.metrics(ds["DEFAULT"].to_numpy(), m.proba(ds))
                add("spurious_shift", seed, "none", sname, n, {k: d[k] for k in ("AUC", "Accuracy", "LogLoss")})
        # strategic adaptation, deployed model = each linear model in turn
        for bnf, (lab, ccost) in [(b, x) for b in S["benefits"] for x in
                                  (("(b) only Xs adjustable", S["cost_causal_b"]), ("(c) Xs cheap, causal costly", S["cost_causal_c"]))]:
            sname = f"strategic {lab}, benefit={bnf:g}"
            costs = {"Xs": S["cost_xs"], "TXN_FREQ": ccost, "BAL_VOL": ccost, "INC_CON": ccost}
            for n in ("LR (all features)", "Causal logistic"):
                m = models[n]
                adj = v2.best_response(m, dte, costs, bnf)
                ds = v2.simulate(world, nte, adj=adj)
                d = v2.metrics(ds["DEFAULT"].to_numpy(), m.proba(ds))
                moved = np.any([adj[c] != 0 for c in adj], axis=0)
                add("spurious_shift", seed, "none", sname, n, {**{k: d[k] for k in ("AUC", "Accuracy", "LogLoss")},
                                                                "share_adapting": moved.mean(),
                                                                "true_default_after": ds["DEFAULT"].mean()})


# ----------------------------------------------------------------------------- aggregation / report
def agg(long, **flt):
    d = long
    for k, v in flt.items():
        d = d[d[k] == v]
    g = d.groupby(["scenario", "model", "metric"])["value"]
    n = g.count()
    t = stats.t.ppf(0.975, (n - 1).clip(lower=1))
    out = pd.DataFrame({"mean": g.mean(), "sd": g.std(), "n": n})
    out["lo"], out["hi"] = out["mean"] - t * out["sd"] / np.sqrt(n), out["mean"] + t * out["sd"] / np.sqrt(n)
    return out


def fmt(r, d=3):
    return f"{r['mean']:.{d}f} ± {r['sd']:.{d}f}"


def md(df):
    cols = list(df.columns)
    s = "| " + " | ".join(map(str, cols)) + " |\n|" + "---|" * len(cols) + "\n"
    for _, r in df.iterrows():
        s += "| " + " | ".join(map(str, r.values)) + " |\n"
    return s


def pivot(long, exp, metrics_, res=None, scen="-", d=3, models=None):
    a = agg(long, experiment=exp, **({"resampling": res} if res else {}))
    models = models or ["LR (all features)", "Decision tree", "Random forest", "Causal logistic"]
    tab = []
    for m in models:
        row = {"Model": m}
        for k in metrics_:
            row[k] = fmt(a.loc[(scen, m, k)], d)
        tab.append(row)
    return pd.DataFrame(tab)


def main(n_seeds):
    cfg = load_config()
    macro = load_macro(cfg)
    seeds = list(range(cfg["v2"]["first_seed"], cfg["v2"]["first_seed"] + n_seeds))
    keep = run_baseline_world(cfg, macro, seeds)
    eff = run_effect_sizes(cfg, keep)
    run_spurious_world(cfg, macro, seeds)
    long = pd.DataFrame(rows)
    long.to_csv(f"{OUT}/long_results.csv", index=False)
    json.dump(eff, open(f"{OUT}/effect_sizes.json", "w"), indent=2, default=str)

    # paired bootstrap on the first seed's test set, AUC(causal) - AUC(other)
    y, P = keep["y"], keep["P"]
    rng = np.random.default_rng(0)
    B = cfg["v2"]["bootstrap_resamples"]
    diffs = {n: [] for n in P if n != "Causal logistic"}
    for _ in range(B):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() == y[i].max():
            continue
        ac = roc_auc_score(y[i], P["Causal logistic"][i])
        for n in diffs:
            diffs[n].append(ac - roc_auc_score(y[i], P[n][i]))
    boot = {n: (np.mean(v), *np.percentile(v, [2.5, 97.5])) for n, v in diffs.items()}

    # figures
    plt.figure(figsize=(5, 4.5))
    for n, p in P.items():
        f, t, _ = roc_curve(y, p)
        plt.plot(f, t, label=f"{n} (AUC {roc_auc_score(y, p):.3f})")
    plt.plot([0, 1], [0, 1], "k:", lw=.8); plt.xlabel("False positive rate"); plt.ylabel("True positive rate")
    plt.legend(fontsize=8, loc="lower right"); plt.tight_layout(); plt.savefig(f"{OUT}/fig_roc.png", dpi=300); plt.close()

    sp = agg(long, experiment="spurious_shift")
    scen_order = ["pre-shift"] + [f"rho -> {r}" for r in cfg["v2"]["spurious"]["shift_rho"]]
    plt.figure(figsize=(6, 4))
    for n in ["LR (all features)", "Decision tree", "Random forest", "Causal logistic"]:
        mu_ = [sp.loc[(s, n, "AUC"), "mean"] for s in scen_order]
        lo = [sp.loc[(s, n, "AUC"), "lo"] for s in scen_order]; hi = [sp.loc[(s, n, "AUC"), "hi"] for s in scen_order]
        plt.errorbar(range(len(scen_order)), mu_, yerr=[np.array(mu_) - lo, np.array(hi) - mu_], marker="o", capsize=3, label=n)
    plt.xticks(range(len(scen_order)), scen_order, fontsize=8); plt.ylabel("AUC (95% CI over seeds)")
    plt.xlabel("U-Xs link after the shift"); plt.legend(fontsize=8); plt.tight_layout()
    plt.savefig(f"{OUT}/fig_spurious_shift.png", dpi=300); plt.close()

    # RESULTS_V2.md
    L = [f"# RESULTS_V2\n\nGenerated by `run_v2.py` ({n_seeds} seeds, {seeds[0]}..{seeds[-1]}). Raw numbers: `{OUT}/long_results.csv`, "
         f"`{OUT}/effect_sizes.json`. Config: `config/params.yaml` (v2 block). Mean ± SD over seeds unless stated.\n"]
    dd = agg(long, experiment="data")
    L.append("## 1. Data (long_results.csv, experiment=data)\n")
    L.append(f"Macro source: real NBS/CBN files; macro months used: {len(macro)} ({macro['year_month'].min()} to {macro['year_month'].max()}).\n")
    corr = macro[v2.MACRO].corr().round(2)
    L.append("Macro correlations (panel_unified.csv):\n\n" + md(corr.reset_index().rename(columns={"index": ""})))
    L.append(f"\nDefault rate: {fmt(dd.loc[('-','-','default_rate')])}; share credit-visible: {fmt(dd.loc[('-','-','share_visible')])}; "
             f"true default rate visible {fmt(dd.loc[('-','-','true_default_visible')])}, invisible {fmt(dd.loc[('-','-','true_default_invisible')])}.\n")
    for res in cfg["v2"]["resampling"]:
        L.append(f"## 2{'a' if res=='none' else 'b'}. Test-set performance, resampling = {res} (experiment=performance)\n")
        L.append(md(pivot(long, "performance", ["AUC", "Accuracy", "Precision", "Recall", "F1", "Kappa", "DeclineRate"], res)))
    L.append("## 3. Paired AUC differences, causal minus other\n")
    t3 = []
    for res in cfg["v2"]["resampling"]:
        for n in ["LR (all features)", "Decision tree", "Random forest"]:
            a = long[(long.experiment == "performance") & (long.resampling == res) & (long.metric == "AUC")]
            dv = a[a.model == "Causal logistic"].set_index("seed")["value"] - a[a.model == n].set_index("seed")["value"]
            ci = stats.t.interval(0.95, len(dv) - 1, loc=dv.mean(), scale=dv.sem()) if len(dv) > 1 else (np.nan, np.nan)
            t3.append({"Resampling": res, "Comparator": n, "Mean diff": f"{dv.mean():+.4f}", "95% CI over seeds": f"[{ci[0]:+.4f}, {ci[1]:+.4f}]",
                       "Seeds causal better": f"{(dv > 0).sum()}/{len(dv)}"})
    L.append(md(pd.DataFrame(t3)))
    L.append(f"\nPaired bootstrap on seed {seeds[0]} test set (resampling none, {B} resamples), AUC(causal) - AUC(other):\n\n" +
             md(pd.DataFrame([{"Comparator": n, "Mean": f"{v[0]:+.4f}", "95% CI": f"[{v[1]:+.4f}, {v[2]:+.4f}]"} for n, v in boot.items()])))
    for res in cfg["v2"]["resampling"]:
        L.append(f"\n## 4{'a' if res=='none' else 'b'}. Fairness, resampling = {res} (experiment=fairness)\n")
        L.append(md(pivot(long, "fairness", ["decline_vis", "decline_inv", "decline_gap", "decline_ratio", "approval_ratio", "TPR_gap", "FPR_gap",
                                              "true_default_vis", "true_default_inv", "calib_gap_vis", "calib_gap_inv"], res)))
    ca = agg(long, experiment="coef_raw")
    true = {"TXN_FREQ": cfg["scm_coefficients"]["gamma_1"], "BAL_VOL": cfg["scm_coefficients"]["gamma_2"],
            "INC_CON": cfg["scm_coefficients"]["gamma_3"], "DIP": cfg["scm_coefficients"]["gamma_4"], "intercept": cfg["scm_coefficients"]["gamma_0"]}
    L.append("\n## 5. Coefficient recovery in the generator's raw units (experiment=coef_raw; unpenalised refit)\n")
    L.append(md(pd.DataFrame([{"Parent": k, "True": v, "Estimated (mean ± SD)": fmt(ca.loc[("-", "-", k)]),
                               "95% CI": f"[{ca.loc[('-','-',k)]['lo']:.3f}, {ca.loc[('-','-',k)]['hi']:.3f}]"} for k, v in true.items()])))
    L.append("\n## 6. Effect sizes on one contrast (effect_sizes.json, seed %d)\n" % seeds[0])
    L.append("```json\n" + json.dumps(eff, indent=2, default=str) + "\n```\n")
    L.append("## 7. Shock scenarios, outcomes regenerated (experiment=shock), resampling = none; AUC then LogLoss\n")
    for met in ("AUC", "LogLoss"):
        a = agg(long, experiment="shock", resampling="none")
        t7 = []
        for s in v2_scen(long):
            row = {"Scenario": s}
            for n in ["LR (all features)", "Decision tree", "Random forest", "Causal logistic"]:
                row[n] = fmt(a.loc[(s, n, met)])
            t7.append(row)
        L.append(f"**{met}**\n\n" + md(pd.DataFrame(t7)))
    ca2 = agg(long, experiment="counterfactual")
    L.append("## 8. Counterfactual (median reference, tau = %.2f; experiment=counterfactual)\n" % cfg["v2"]["counterfactual"]["flag_tau"])
    L.append(md(pd.DataFrame([{"Quantity": k, "mean ± SD": fmt(ca2.loc[("-", "Causal logistic", k)])} for k in
                              ["flag_rate_declines", "flag_rate_approvals", "declines_flip_to_approve", "n_declines"]])))
    L.append("\n## 9. Spurious-feature experiment (experiment=spurious_shift; trained pre-shift, outcomes regenerated)\n")
    sc_all = list(dict.fromkeys(long[long.experiment == "spurious_shift"]["scenario"]))
    for met in ("AUC", "Accuracy", "LogLoss"):
        t9 = []
        for s in sc_all:
            row = {"Scenario": s}
            for n in ["LR (all features)", "Decision tree", "Random forest", "Causal logistic"]:
                row[n] = fmt(sp.loc[(s, n, met)]) if (s, n, met) in sp.index else "n/a"
            t9.append(row)
        L.append(f"**{met}**\n\n" + md(pd.DataFrame(t9)))
    sd_ = agg(long, experiment="data", scenario="spurious_world")
    L.append(f"\nSpurious world: default rate {fmt(sd_.loc[('spurious_world','-','default_rate')])}; corr(Xs, DEFAULT) {fmt(sd_.loc[('spurious_world','-','corr_Xs_DEFAULT')])}.\n")
    for s in [x for x in sc_all if x.startswith("strategic")]:
        for n in ("LR (all features)", "Causal logistic"):
            L.append(f"- {s}, {n}: share of applicants adapting {fmt(sp.loc[(s, n, 'share_adapting')])}; default rate after adaptation {fmt(sp.loc[(s, n, 'true_default_after')])}")
    L.append("\n\nFigures: `outputs_v2/fig_roc.png`, `outputs_v2/fig_spurious_shift.png`.\n")
    L.append("\nNot done: the Gois et al. decomposition into incomplete-information, transfer and entropy terms.\n")
    open("RESULTS_V2.md", "w", encoding="utf-8").write("\n".join(L))
    print("wrote RESULTS_V2.md")


def v2_scen(long):
    return list(dict.fromkeys(long[long.experiment == "shock"]["scenario"]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=None)
    a = ap.parse_args()
    main(a.seeds or load_config()["v2"]["n_seeds"])
