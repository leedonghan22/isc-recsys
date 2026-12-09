"""Supplementary Section S5 -- controlled synthetic skewness sweep (ML-10M base).

Remaps ML-10M ratings to seven skewness targets (variance free), retrains the
same MF, applies ISC at K*, and records the mechanism quantities: within-group
score variance Var_G, curvature A_G, boundary density D_G, the required
deviation max|gamma-1|, iterations, RMSE cost, and gap reduction.

The five seeds within a skewness level are repeated measurements, so the
correlations (Table S17) are computed over the seven level means with exact
permutation p-values and Holm adjustment (analyze_synthetic.py), not over the
35 runs.  As stated in S5, the sweep uses the same-fold protocol: its upstream
quantities (Var_G, A_G) do not depend on the tuning fold, its downstream
quantities (iterations, deviation, RMSE change) are in-sample.
"""
import numpy as np
import pandas as pd

import _common as C
from src import data as D, model as M, isc, pipeline
from src.metrics import evaluate, var_group, boundary_density
from src import synthetic as SY
import torch

from analyze_synthetic import analyze

TARGET_SKEWS = [-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0]


def run_cell(cfg, train_raw, test, target_skew, seed, K):
    pipeline.set_seed(seed)
    device = M.get_device()
    tr_s, te_s, ach = SY.reshape_to_target_skew(train_raw, test, target_skew, seed=seed)

    groups = SY.quantile_groups(tr_s, fraction=0.10)
    train = D.filter_items(tr_s, cfg.min_item_ratings)
    users, items, u2i, i2i = M.build_index(train)
    mf = M.train_mf(train, users, items, u2i, i2i, cfg, device, progress=False)

    res = isc.tune(mf, users, items, u2i, i2i, groups, val_df=te_s, cfg=cfg, K=K)
    varG = var_group(mf, train, groups, u2i, i2i, "generous")
    sK = isc.compute_sK_raw(mf, users, items, u2i, K)
    aG = isc.compute_ag_cg(mf, train, groups, u2i, i2i, sK, cfg.beta_sig)["generous"][0]
    dG, dG_old = boundary_density(mf, users, groups, u2i, items, i2i, K)

    b, f = res["baseline"], res["final"]
    red = ((abs(b["recall_gap"]) - abs(f["recall_gap"])) / abs(b["recall_gap"]) * 100
           if abs(b["recall_gap"]) > 0 else float("nan"))
    return {
        "S_R": target_skew, "seed": seed, "rating_var": ach["var"],
        "Var_G": varG, "A_G": aG, "D_G": dG, "D_G_oldfrac": dG_old,
        "max_dev": abs(max(res["gamma_H"] - 1, 1 - res["gamma_G"])),
        "iters": res["iters"], "dRMSE_pct": (f["rmse"] - b["rmse"]) / b["rmse"] * 100,
        "gap_reduction_pct": red, "converged": res["converged"],
    }


def main():
    ap = C.base_parser("Supplementary S5: synthetic skewness sweep")
    ap.set_defaults(dataset="ml-10m")
    ap.add_argument("--seeds", type=int, default=5)
    args = ap.parse_args()
    cfg = C.make_config("ml-10m", args)
    K = cfg.anchor_k

    train_raw, _, test = D.load_split(cfg, seed=0)  # base data fixed; skew is remapped

    rows = []
    for sr in TARGET_SKEWS:
        for s in range(args.seeds):
            rows.append(run_cell(cfg, train_raw, test, sr, s, K))
            print(f"  S_R={sr:+.1f} seed={s} done")
    runs = pd.DataFrame(rows)
    C.save_csv(runs, args.out_dir, "s5_synthetic_runs.csv")

    # level means and correlations over the seven levels (Table S16, Table S17)
    level, corr = analyze(runs)
    C.save_csv(level, args.out_dir, "s5_synthetic_levels.csv")
    C.save_csv(corr, args.out_dir, "s5_synthetic_spearman.csv")
    print(corr.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

if __name__ == "__main__":
    main()
