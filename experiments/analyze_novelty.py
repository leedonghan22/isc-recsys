"""Second-round analyses of the revision outputs (CSV only; seconds).

    py experiments/analyze_novelty.py

Reads results/revision/rev_<ds>_isc.csv and rev_<ds>_gamma_acc.csv and writes
results/revision/novelty.md, novelty_*.csv, Fig1.pdf and Fig2.pdf:

  A. Group-level NDCG@K before/after ISC (reviewer 3).
  B. Validation detectability gate: gated ISC (calibrate only if the validation
     gap's bootstrap CI excludes 0, else gamma = 1) versus ungated ISC, overall,
     per dataset, and stratified by cutoff; harmful runs (|gap| widened).
  C. Validation-only forecast of the test accuracy cost.  For each run,
        dMSE_g = A_g (g-1)^2 + 2 (A_g - B_g)(g-1)          (exact identity)
     is evaluated with A_g, B_g measured on the VALIDATION fold and the tuned
     factor, aggregated with the group shares w_g of in-catalog VALIDATION
     pairs (artifacts/<ds>/release/shares.csv, written by export_artifacts.py),
     and converted to a relative RMSE change using the validation RMSE.  Every
     input is available before the test fold is touched.  It is compared with
     the observed test RMSE change.  A sensitivity run uses the test-fold shares
     instead; the test identity dMSE = sum_g w_g dMSE_g is evaluated only as a
     check of the counted test shares, never as an input to the forecast.
  D. Inference across dataset-by-cutoff cells: paired seed-level t-test of
     d_s = |gap_BL| - |gap_ISC| per cell (base MF, raw and fallback), with Holm
     and Benjamini-Hochberg adjustment over the 15 cells of each family.
  Fig1: test |gap| vs K, baseline / ISC / gated ISC.
  Fig2: validation-only forecast vs observed test RMSE change.
"""
import math
import os

import numpy as np
import pandas as pd
from scipy import stats

import _common as C

OUT = os.path.join(C.RESULTS_DIR, "revision")
DS = ["ml-10m", "ml-1m", "books"]
NAMES = {"ml-10m": "ML-10M", "ml-1m": "ML-1M", "books": "Books"}


def t95(x):
    x = np.asarray(x, float)
    n = len(x)
    m = float(x.mean())
    if n < 2:
        return m, m, m
    tc = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365,
          8: 2.306, 9: 2.262}.get(n - 1, 1.96)
    h = tc * float(x.std(ddof=1)) / math.sqrt(n)
    return m, m - h, m + h


def fci(x, nd=4):
    m, lo, hi = t95(x)
    return f"{m:+.{nd}f} [{lo:+.{nd}f}, {hi:+.{nd}f}]"


def md(df):
    cols = list(df.columns)
    out = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    out += ["| " + " | ".join(str(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join(out)


def main():
    isc = pd.concat([pd.read_csv(os.path.join(OUT, f"rev_{d}_isc.csv")) for d in DS], ignore_index=True)
    acc = pd.concat([pd.read_csv(os.path.join(OUT, f"rev_{d}_gamma_acc.csv")) for d in DS], ignore_index=True)
    acc = acc.set_index(["dataset", "model", "seed", "fold", "group"])
    sec = []

    # ---------------- A. group NDCG ----------------
    mf = isc[isc.model == "mf"].copy()
    rows = []
    for (ds, K), s in mf.groupby(["dataset", "K"], sort=False):
        nb, ni = s.test_base_ndcg_gap.abs(), s.test_isc_ndcg_gap.abs()
        rows.append({"Dataset": NAMES[ds], "K": K,
                     "NDCG harsh": f"{s.test_base_ndcg_h.mean():.4f} -> {s.test_isc_ndcg_h.mean():.4f}",
                     "NDCG generous": f"{s.test_base_ndcg_g.mean():.4f} -> {s.test_isc_ndcg_g.mean():.4f}",
                     "dNDCG harsh": fci(s.test_isc_ndcg_h - s.test_base_ndcg_h),
                     "dNDCG generous": fci(s.test_isc_ndcg_g - s.test_base_ndcg_g),
                     "|NDCG gap| base -> ISC": f"{nb.mean():.4f} -> {ni.mean():.4f}",
                     "NDCG-gap reduction": f"{100 * (1 - ni.mean() / nb.mean()):.0f}%"})
    A = pd.DataFrame(rows)
    A.to_csv(os.path.join(OUT, "novelty_group_ndcg.csv"), index=False)
    sec.append(("A. Group-level NDCG@K, test fold (base MF, mean over seeds, 95% CI)", A))

    # ---------------- B. detectability gate ----------------
    mf["b"] = mf.test_base_recall_gap.abs()
    mf["i"] = mf.test_isc_recall_gap.abs()
    mf["gated"] = np.where(mf.val_measurable, mf.i, mf.b)
    mf["d"] = mf.b - mf.i
    mf["rm_isc"] = 100 * (mf.test_rmse_isc / mf.test_rmse_base - 1)
    mf["rm_gt"] = np.where(mf.val_measurable, mf.rm_isc, 0.0)
    red = lambda b, x: f"{100 * (1 - x.sum() / b.sum()):.0f}%"
    rows = []
    for ds, s in list(mf.groupby("dataset", sort=False)) + [("all", mf)]:
        rows.append({"Dataset": NAMES.get(ds, "All"), "Runs": len(s),
                     "Calibrated by gate": f"{int(s.val_measurable.sum())}/{len(s)}",
                     "Pooled red. ungated": red(s.b, s.i), "Pooled red. gated": red(s.b, s["gated"]),
                     "Runs widened ungated": f"{int((s.i > s.b).sum())}/{len(s)}",
                     "Runs widened gated": f"{int((s["gated"] > s.b).sum())}/{len(s)}",
                     "Mean dRMSE% ungated": f"{s.rm_isc.mean():+.2f}",
                     "Mean dRMSE% gated": f"{s.rm_gt.mean():+.2f}"})
    B1 = pd.DataFrame(rows)
    rows = []
    for band, s in (("K = 5", mf[mf.K == 5]), ("K = 10", mf[mf.K == 10]), ("K = 20", mf[mf.K == 20]),
                    ("K >= 20", mf[mf.K >= 20]), ("K >= 50", mf[mf.K >= 50])):
        for flag, lab in ((True, "detectable"), (False, "not detectable")):
            t = s[s.val_measurable == flag]
            if len(t):
                rows.append({"Cutoffs": band, "Validation gap": lab, "Runs": len(t),
                             "Pooled red.": red(t.b, t.i), "Improved": f"{int((t.d > 0).sum())}/{len(t)}"})
    B2 = pd.DataFrame(rows)
    harm = mf[mf.i > mf.b]
    note = (f"Runs in which ungated ISC widened the test gap: {len(harm)}; of these, "
            f"{int((~harm.val_measurable).sum())} had a non-detectable validation gap.")
    B1.to_csv(os.path.join(OUT, "novelty_gate.csv"), index=False)
    B2.to_csv(os.path.join(OUT, "novelty_gate_by_K.csv"), index=False)
    sec.append(("B1. Detectability gate (base MF, all cutoffs and seeds)", B1))
    sec.append(("B2. Transfer by validation detectability within cutoff bands (datasets pooled). " + note, B2))

    # ---------------- C. validation-only cost forecast ----------------
    rows = []
    for r in isc.itertuples():
        rec = {"dataset": r.dataset, "model": r.model, "seed": r.seed, "K": r.K,
               "obs_dmse": r.test_rmse_isc ** 2 - r.test_rmse_base ** 2,
               "obs_rel": r.test_rmse_isc / r.test_rmse_base - 1, "val_rmse": r.val_rmse_base}
        for g, gam in (("harsh", r.gamma_H), ("generous", r.gamma_G)):
            for fold in ("val", "test"):
                a, b = acc.loc[(r.dataset, r.model, r.seed, fold, g), ["A_g", "B_g"]]
                dl = gam - 1.0
                rec[f"{fold}_{g}"] = a * dl * dl + 2 * dl * (a - b)
                rec[f"{fold}2_{g}"] = a * dl * dl
        rows.append(rec)
    P = pd.DataFrame(rows)
    # group shares of in-catalog held-out pairs, counted by export_artifacts.py (label-free)
    W = {}
    for ds in DS:
        sh = pd.read_csv(os.path.join(OUT, "artifacts", ds, "release", "shares.csv")).set_index("fold")
        W[ds] = {f: (float(sh.loc[f, "share_harsh"]), float(sh.loc[f, "share_generous"])) for f in ("val", "test")}
    # check only: the counted test shares reproduce the observed test dMSE through the exact identity
    resid = {}
    for ds in DS:
        s = P[P.dataset == ds]
        wh, wg = W[ds]["test"]
        resid[ds] = float(np.abs(wh * s.test_harsh + wg * s.test_generous - s.obs_dmse).max())

    def forecast(pre, fold):
        tot = np.array([W[d][fold][0] * h + W[d][fold][1] * g for d, h, g in
                        zip(P.dataset, P[pre + "harsh"], P[pre + "generous"])])
        return np.sqrt(P.val_rmse ** 2 + tot) / P.val_rmse - 1

    P["pred_rel_full"] = forecast("val_", "val")          # primary: validation statistics and validation shares
    P["pred_rel_second"] = forecast("val2_", "val")       # second-order term only
    P["pred_rel_full_testshare"] = forecast("val_", "test")   # sensitivity: test-fold shares
    P.to_csv(os.path.join(OUT, "novelty_cost_forecast_runs.csv"), index=False)
    rows = []
    for (ds, m), s in list(P.groupby(["dataset", "model"], sort=False)) + [(("all", "all"), P)]:
        ob, pf, p2 = 100 * s.obs_rel, 100 * s.pred_rel_full, 100 * s.pred_rel_second
        pt = 100 * s.pred_rel_full_testshare
        rows.append({"Dataset": NAMES.get(ds, "All"), "Model": m, "Runs": len(s),
                     "Observed dRMSE% (mean)": f"{ob.mean():+.2f}",
                     "Forecast, Eq. 6 (mean)": f"{pf.mean():+.2f}",
                     "Forecast, 2nd order only (mean)": f"{p2.mean():+.2f}",
                     "Pearson r (Eq. 6)": f"{stats.pearsonr(pf, ob)[0]:.3f}",
                     "Spearman (Eq. 6)": f"{stats.spearmanr(pf, ob)[0]:.3f}",
                     "MAE pp (Eq. 6)": f"{np.abs(pf - ob).mean():.3f}",
                     "Max abs. error pp (Eq. 6)": f"{np.abs(pf - ob).max():.3f}",
                     "MAE pp (2nd only)": f"{np.abs(p2 - ob).mean():.3f}",
                     "Sensitivity, test shares: r": f"{stats.pearsonr(pt, ob)[0]:.3f}",
                     "Sensitivity, test shares: MAE pp": f"{np.abs(pt - ob).mean():.3f}"})
    Cc = pd.DataFrame(rows)
    Cc.to_csv(os.path.join(OUT, "novelty_cost_forecast.csv"), index=False)
    sub = {"MovieLens (60 runs)": P[P.dataset != "books"], "Books (30 runs)": P[P.dataset == "books"]}
    rows = []
    for lab, s in sub.items():
        ob, pf = 100 * s.obs_rel, 100 * s.pred_rel_full
        rows.append({"Subset": lab, "Pearson r": f"{stats.pearsonr(pf, ob)[0]:.3f}",
                     "Spearman": f"{stats.spearmanr(pf, ob)[0]:.3f}", "MAE pp": f"{np.abs(pf - ob).mean():.3f}",
                     "Mean forecast - observed pp": f"{(pf - ob).mean():+.3f}"})
    Cs = pd.DataFrame(rows)
    wtxt = "; ".join(f"{NAMES[d]}: validation w_H={W[d]['val'][0]:.4f}, w_G={W[d]['val'][1]:.4f}, "
                     f"test w_H={W[d]['test'][0]:.4f}, w_G={W[d]['test'][1]:.4f} "
                     f"(test identity check, max residual {resid[d]:.1e})" for d in DS)
    rows = []
    for ds in DS:
        s = P[P.dataset == ds]
        for g in ("harsh", "generous"):
            rows.append({"Dataset": NAMES[ds], "Group": g,
                         "r(val forecast, test exact)": f"{stats.pearsonr(s['val_' + g], s['test_' + g])[0]:.3f}",
                         "Sign agreement": f"{(np.sign(s['val_' + g]) == np.sign(s['test_' + g])).mean():.2f}"})
    Cg = pd.DataFrame(rows)
    sec.append(("C1. Validation-only forecast of the test RMSE change (all runs). Shares: " + wtxt, Cc))
    sec.append(("C1b. Validation-only forecast by dataset family", Cs))
    sec.append(("C2. Group-level forecast of the test MSE change", Cg))

    # ---------------- D. inference across cells ----------------
    def holm(p):
        p = np.asarray(p, float); n = len(p); o = np.argsort(p); adj = np.empty(n); run = 0.0
        for i, j in enumerate(o):
            run = max(run, min(1.0, (n - i) * p[j])); adj[j] = run
        return adj

    def bh(p):
        p = np.asarray(p, float); n = len(p); o = np.argsort(p)[::-1]; adj = np.empty(n); run = 1.0
        for i, j in enumerate(o):
            run = min(run, n * p[j] / (n - i)); adj[j] = run
        return adj

    rows = []
    for (ds, K), s in mf.groupby(["dataset", "K"], sort=False):
        for lab, col in (("raw", "test_isc_recall_gap"), ("fallback", "test_isc_fallback_recall_gap")):
            d = s.test_base_recall_gap.abs() - s[col].abs()
            tt = stats.ttest_1samp(d, 0.0)
            rows.append({"family": lab, "Dataset": NAMES[ds], "K": K, "mean d": d.mean(),
                         "narrowed": int((d > 0).sum()), "t": tt.statistic, "p": tt.pvalue})
    D = pd.DataFrame(rows)
    for lab in ("raw", "fallback"):
        m = D.family == lab
        D.loc[m, "p Holm"] = holm(D.loc[m, "p"])
        D.loc[m, "p BH"] = bh(D.loc[m, "p"])
    D.to_csv(os.path.join(OUT, "novelty_multiplicity.csv"), index=False)
    Dm = D.copy()
    for c in ("mean d",):
        Dm[c] = Dm[c].map(lambda v: f"{v:+.4f}")
    for c in ("t",):
        Dm[c] = Dm[c].map(lambda v: f"{v:+.2f}")
    for c in ("p", "p Holm", "p BH"):
        Dm[c] = Dm[c].map(lambda v: f"{v:.3f}")
    sec.append(("D. Paired seed-level t-tests per cell (base MF, five seeds), Holm and BH over the 15 cells", Dm))

    with open(os.path.join(OUT, "novelty.md"), "w", encoding="utf-8") as f:
        for t, df in sec:
            f.write(f"## {t}\n\n{md(df)}\n\n")
    print(f"[saved] {os.path.join(OUT, 'novelty.md')}")

    # ---------------- figures ----------------
    # PeerJ figure rules: multipart figures labelled (A), (B), ...; vector PDF that fits a
    # US Letter page with 2.5 cm margins (6.5 in wide); PNG at 3000 px; colour is never the
    # only cue (each series also has its own marker and line style). Colours: fixed
    # categorical order, checked for colour-vision deficiency.
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.linewidth": 0.6, "xtick.major.width": 0.6,
                         "ytick.major.width": 0.6, "pdf.fonttype": 42})
    C1, C2, C3 = "#2a78d6", "#eb6834", "#1baf7a"     # blue, orange, aqua
    W = 6.5
    PNG_DPI = 3000 / W

    def style(ax):
        ax.grid(axis="y", color="0.9", lw=0.5)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)

    fig, axes = plt.subplots(1, 3, figsize=(W, 2.45))
    series = (("b", "Baseline MF", C1, "-", "o"), ("i", "ISC (validation-tuned)", C2, "-", "s"),
              ("gated", "Gated ISC", C3, "--", "^"))
    for ax, ds, L in zip(axes, DS, "ABC"):
        s = mf[mf.dataset == ds]
        Ks = sorted(s.K.unique())
        for col, lab, c, ls, m in series:
            st = [t95(s[s.K == K][col]) for K in Ks]
            ax.plot(Ks, [x[0] for x in st], marker=m, ms=4, lw=1.3, ls=ls, color=c, label=lab)
            if col != "gated":
                ax.fill_between(Ks, [max(x[1], 0) for x in st], [x[2] for x in st], color=c, alpha=0.14, lw=0)
        ax.set_title(f"({L})  {NAMES[ds]}", loc="left", fontsize=8.5, fontweight="bold")
        ax.set_xlabel("Cutoff $K$")
        ax.set_xscale("log")
        ax.set_xticks(Ks)
        ax.set_xticklabels([str(k) for k in Ks])
        ax.minorticks_off()
        ax.set_ylim(bottom=0)
        style(ax)
    axes[0].set_ylabel(r"Test gap $|\Delta|$")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.9), w_pad=1.0)
    fig.savefig(os.path.join(OUT, "Fig1.pdf"))
    fig.savefig(os.path.join(OUT, "Fig1.png"), dpi=PNG_DPI)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(W, 2.9))
    mk = {"ml-10m": ("o", C1), "ml-1m": ("s", C2), "books": ("^", C3)}
    for ax, sub, ttl, L in ((axes[0], P[P.dataset != "books"], "MovieLens", "A"),
                            (axes[1], P[P.dataset == "books"], "Books", "B")):
        for ds, s in sub.groupby("dataset"):
            ax.scatter(100 * s.pred_rel_full, 100 * s.obs_rel, s=16, marker=mk[ds][0], color=mk[ds][1],
                       alpha=0.85, lw=0, label=NAMES[ds])
        lim = [min(0, 100 * sub[["pred_rel_full", "obs_rel"]].values.min()) - 0.05,
               100 * sub[["pred_rel_full", "obs_rel"]].values.max() * 1.05 + 0.05]
        ax.plot(lim, lim, color="0.55", lw=0.8, ls=":")
        ax.set_xlim(lim)
        ax.set_ylim(lim)
        ax.set_xlabel("Validation-only forecast (% RMSE)")
        ax.set_ylabel("Observed on test (% RMSE)")
        ax.set_title(f"({L})  {ttl}", loc="left", fontsize=8.5, fontweight="bold")
        if sub.dataset.nunique() > 1:          # a single-series panel is named by its title
            ax.legend(frameon=False, fontsize=7.5, loc="upper left")
        style(ax)
    fig.tight_layout(w_pad=2.0)
    fig.savefig(os.path.join(OUT, "Fig2.pdf"))
    fig.savefig(os.path.join(OUT, "Fig2.png"), dpi=PNG_DPI)
    plt.close(fig)
    print("[saved] Fig1.pdf/png, Fig2.pdf/png")


if __name__ == "__main__":
    main()
