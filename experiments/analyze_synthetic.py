"""Supplementary Section S5 -- statistics of the controlled synthetic sweep.

    py experiments/analyze_synthetic.py [--runs results/s5_synthetic_runs.csv]

The manipulated factor is the rating distribution (seven skewness levels); the
five MF seeds within a level are repeated measurements, not independent
observations.  Correlations are therefore computed over the seven LEVEL MEANS
(Spearman), with exact two-sided permutation p-values over all 7! = 5,040
orderings and Holm adjustment over the nine relationships tested (Table S17).
Reads the per-run CSV written by run_synthetic_sweep.py and writes
s5_synthetic_levels.csv and s5_synthetic_spearman.csv next to it.
"""
import argparse
import itertools
import os

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import _common as C

# (label, x column, y column); "iters_median_m05" uses the median over seeds at S_R = -0.5
LINKS = [
    ("rating variance -> Var_G", "rating_var", "Var_G"),
    ("rating variance -> A_G", "rating_var", "A_G"),
    ("Var_G -> D_G", "Var_G", "D_G"),
    ("Var_G -> iterations (mean)", "Var_G", "iters"),
    ("Var_G -> iterations (median at S_R=-0.5)", "Var_G", "iters_median_m05"),
    ("Var_G -> max|gamma_g - 1|", "Var_G", "max_dev"),
    ("Var_G -> dRMSE", "Var_G", "dRMSE_pct"),
    ("D_G -> dRMSE", "D_G", "dRMSE_pct"),
    ("|S_R| -> Var_G", "abs_S_R", "Var_G"),
]


def exact_spearman(x, y):
    """Spearman rho and exact two-sided permutation p-value (all n! orderings)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    rho = spearmanr(x, y)[0]
    hits = total = 0
    for perm in itertools.permutations(range(len(y))):
        total += 1
        hits += abs(spearmanr(x, y[list(perm)])[0]) >= abs(rho) - 1e-12
    return rho, hits / total


def holm(p):
    p = np.asarray(p, float)
    n, order = len(p), np.argsort(p)
    adj, run = np.empty(n), 0.0
    for i, j in enumerate(order):
        run = max(run, min(1.0, (n - i) * p[j]))
        adj[j] = run
    return adj


def level_table(runs):
    lev = runs.groupby("S_R").mean(numeric_only=True).reset_index()
    lev["abs_S_R"] = lev.S_R.abs()
    med = runs.groupby("S_R").iters.median()
    # the one level with a run at T_max (S_R = -0.5) enters this link with its median
    lev["iters_median_m05"] = [med[s] if np.isclose(s, -0.5) else it for s, it in zip(lev.S_R, lev.iters)]
    return lev.sort_values("rating_var")


def analyze(runs):
    lev = level_table(runs)
    rows = []
    for lab, a, b in LINKS:
        rho, p = exact_spearman(lev[a], lev[b])
        rows.append({"relationship": lab, "rho": rho, "p_exact": p})
    out = pd.DataFrame(rows)
    out["p_holm"] = holm(out.p_exact)
    return lev, out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", default=os.path.join(C.RESULTS_DIR, "s5_synthetic_runs.csv"))
    args = ap.parse_args()
    runs = pd.read_csv(args.runs)
    lev, out = analyze(runs)
    d = os.path.dirname(os.path.abspath(args.runs))
    C.save_csv(lev, d, "s5_synthetic_levels.csv")
    C.save_csv(out, d, "s5_synthetic_spearman.csv")
    print(out.to_string(index=False, float_format=lambda v: f"{v:.3f}"))


if __name__ == "__main__":
    main()
