# Interaction-Score Calibration (ISC)

Code to reproduce the experiments in *"Interaction-Score Calibration for Ranking
Parity in Latent-Factor Recommender Systems."*

ISC is a lightweight post-processing calibrator for biased matrix-factorization
recommenders. It rescales only the interaction term of a trained model by a
per-group scalar `gamma_g`, tuned offline by an anti-symmetric sign update, so
it needs no retraining and no demographic data. As a representative application
it equalizes Recall@K between behaviourally defined harsh and generous raters.

## Repository layout

```
isc-recsys/
├── src/                       shared, dataset-agnostic library
│   ├── config.py              hyper-parameters + dataset-path resolution
│   ├── data.py                loaders (ML-1M/10M, Books), grouping, splitting
│   ├── model.py               BiasedMF + training
│   ├── isc.py                 ISC: A_g/C_g, lambda_max, the sign-update tuner
│   ├── metrics.py             Recall@K, NDCG@K, RMSE, gap, Var_G, boundary density
│   ├── baselines.py           re-ranking/monotone baselines (Supplementary S6)
│   ├── synthetic.py           skew remapping + quantile grouping (Supplementary S5)
│   ├── revision.py            leakage-free protocol used for every main-text number
│   └── pipeline.py            shared load -> group -> filter -> train flow
├── experiments/               thin drivers, one per table/figure
├── configs/datasets.yaml      YOU create this (see below)
├── scripts/download_data.sh   dataset download notes
└── results/                   CSV outputs land here
```

## Setup

```bash
pip install -r requirements.txt
cp configs/datasets.example.yaml configs/datasets.yaml
# then edit configs/datasets.yaml to point at your local dataset folders
```

The datasets are public and are **not** redistributed here:

- MovieLens 1M / 10M — https://grouplens.org/datasets/movielens/ (folders with `ratings.dat`)
- Amazon Books 5-core — https://cseweb.ucsd.edu/~jmcauley/datasets/amazon_v2/ (`Books_5.json`, one JSON per line)

`bash scripts/download_data.sh` prints these links.

## Reproducing the paper

Every driver reads `configs/datasets.yaml` and writes CSV files to `results/`.
`--dataset` selects `ml-10m`, `ml-1m`, `books`, or `all`.

### Manuscript and Supplementary Sections S1-S4 (leakage-free protocol)

All numbers in the main text come from one driver per dataset:

```bash
python experiments/run_revision.py --dataset ml-1m --quick   # smoke test (minutes)
python experiments/run_revision.py --dataset all             # full run
python experiments/make_revision_tables.py                   # tables + figure
python experiments/analyze_revision.py                       # paired tests, detectability
python experiments/analyze_novelty.py                        # group NDCG, gate, validation-only cost forecast,
                                                             # per-cell tests with Holm/BH adjustment, Fig1/Fig2
python experiments/run_ablation.py --dataset ml-10m          # scaling-strategy ablation (K=20)
python experiments/export_artifacts.py --dataset all         # folds, groups, catalogs, rating stats, checksums
python experiments/export_artifacts.py --dataset all --verify   # check regenerated folds against the checksums
python experiments/run_revision.py --dataset all --save_factors   # also store trained MF factors
```

Protocol (`src/revision.py`):

- **Split.** Temporal 3-way split per user: test = 5 most recent interactions,
  validation = the 5 before them, training = the rest. Split seed 0; MF seeds 0-4.
- **No leakage.** The base MF is trained on training data only, harsh/generous
  groups are defined on training data only, (gamma_H, gamma_G) are tuned on the
  validation fold, and the test fold is evaluated once with frozen factors.
- **Candidate set.** Items with >= 100 training interactions (all datasets).
  Relevant held-out items outside this catalog are excluded from the Recall
  denominator; users with no relevant in-catalog item are not evaluated.
  Books additionally keeps users with >= 100 reviews in `Books_5.json` before
  splitting. ML-10M uses the first 10,000 distinct user IDs in file order.
- **Already-observed items** (training items when ranking for validation;
  training + validation items when ranking for test) are excluded from the full
  ranking. `--no_mask_seen` restores the original behaviour (no exclusion).
- **Tuning.** Same anti-symmetric sign update as `src/isc.py`
  (step = gamma_lr * (1 + lam_mult) = 0.0199; tolerance
  eps = max(0.2 * |baseline validation gap|, 1e-4); at most 500 iterations).
  A run fails if it does not converge or any gamma leaves [1/5, 5]; a failed
  run reverts to gamma = 1 ("fallback"). Both raw and fallback results are reported.
- **Uncertainty.** User-level bootstrap (1,000 resamples within each group) for
  the gap; t-based 95% CIs across the five MF seeds.
- **Comparators.** Validation grid search over (gamma_H, gamma_G) in
  [1/4, 4]^2 (17 x 17 log grid) at K=20; an L2-regularised MF whose
  (L2, d) is chosen on validation RMSE from {0.001, 0.01, 0.1} x {5, 32}.
- **Diagnostics.** Item-bias-only and popularity rankers, group descriptives,
  and gamma_acc = B_g / A_g on train / validation / test.
- **Validation gate.** Calibrate only when the user-level bootstrap interval of
  the validation gap excludes zero (`val_measurable` in the CSV); otherwise keep gamma = 1.
- **Cost forecast (validation-only).** dMSE_g = A_g (g-1)^2 + 2 A_g (1 - gamma_acc_g)(g-1),
  evaluated with validation A_g and gamma_acc_g and weighted by the group shares of
  *validation* pairs (`artifacts/<ds>/release/shares.csv`). No test-fold quantity enters
  the forecast; test-fold shares are used only in a labelled sensitivity column and in a
  check of the exact identity.
- **Inference.** Intervals and paired tests are per dataset-by-cutoff cell and
  unadjusted; `novelty_multiplicity.csv` adds Holm and Benjamini-Hochberg adjustment
  over the 15 cells of the base model (raw and fallback families).
- **Ablation.** ISC versus rank-equivalent item-bias scaling, whole-score scaling,
  user-bias shift, a single global factor, and one-sided factors.

### Released artifacts and data licence

`export_artifacts.py` writes two folders per dataset under `results/revision/artifacts/<ds>/`:

- `release/` (archived): catalog item ids, every user's relative positivity and group
  (with `in_catalog_index`, which marks the users that are scored and evaluated),
  group shares of held-out pairs (validation and test), rating statistics (Table 1 skewness, 5-star share),
  and `checksums.sha256` with the SHA-256 of the canonical CSV of each fold.
- `local/` (never committed): the training, validation and test folds themselves.

The MovieLens licence does not permit redistribution of the ratings, and the Amazon
ratings are not redistributed either. Download the original files, run
`export_artifacts.py`, and use `--verify` to confirm that the regenerated folds match
the archived checksums. Trained factors (`--save_factors`) are also kept local.

### Where each number of the paper comes from

| Paper item | Driver(s) | Output in `results/revision/` |
|---|---|---|
| Table 1 (data and groups) | `run_revision.py`, `export_artifacts.py` | `rev_<ds>_data.csv`, `rev_<ds>_groups.csv`, `artifacts/<ds>/release/` |
| Table 2 (reference-ranker diagnostic) | `run_revision.py`, `make_revision_tables.py` | `rev_<ds>_diag.csv`, `rev_<ds>_spread.csv`, `tables.md` |
| Table 3, Figure 1 (leakage-free main results) | `run_revision.py`, `make_revision_tables.py`, `analyze_revision.py`, `analyze_novelty.py` | `rev_<ds>_isc.csv`, `tables.md`, `analysis.md`, `Fig1.pdf` |
| Table 4 (validation detectability, exploratory) | `analyze_novelty.py` | `novelty_gate.csv`, `novelty_gate_by_K.csv` |
| Table 5 (absolute utility) | `make_revision_tables.py`, `analyze_revision.py` | `tables.md`, `analysis.md` |
| Table 6, Figure 2 (validation-only cost forecast) | `analyze_novelty.py` | `novelty_cost_forecast.csv`, `novelty_cost_forecast_runs.csv`, `Fig2.pdf` |
| Table 7 (ablation of scaling strategies) | `run_ablation.py` | `rev_ml-10m_ablation.csv` |
| Table 8 (regularized MF, grid comparator) | `run_revision.py`, `make_revision_tables.py` | `rev_<ds>_grid.csv`, `rev_<ds>_regselect.csv`, `tables.md` |
| S1 (data accounting, shares, sample description) | `export_artifacts.py`, `run_revision.py` | `artifacts/<ds>/release/`, `rev_ml-10m_ks.csv` |
| S2 (paired tests with Holm adjustment, utility, group NDCG, gate per cell, per-seed outcomes) | `analyze_revision.py`, `analyze_novelty.py`, `make_revision_tables.py` | `analysis.md`, `novelty_multiplicity.csv`, `novelty_group_ndcg.csv`, `novelty_gate_by_K.csv`, `tables.md` |
| S3 (ablation per seed, regularized MF, grid search) | `run_ablation.py`, `run_revision.py` | `rev_ml-10m_ablation.csv`, `rev_<ds>_regselect.csv`, `rev_<ds>_grid.csv` |
| S4 (gap and accuracy diagnostics, cost forecast) | `make_revision_tables.py`, `analyze_novelty.py` | `tables.md`, `rev_<ds>_gamma_acc.csv`, `novelty_cost_forecast*.csv` |
| S5 (controlled synthetic sweep) | `run_synthetic_sweep.py --seeds 5`, `analyze_synthetic.py` | `results/s5_synthetic_runs.csv`, `s5_synthetic_levels.csv`, `s5_synthetic_spearman.csv` |
| S6 (in-sample same-fold results) | see the next section | `results/` |

`rev_ml-10m_ks.csv` also lists two-sample test p-values; the paper reports only the
Kolmogorov-Smirnov distance, because the 10,000-user sample is part of the full dataset.

### Supplementary Section S5: controlled synthetic sweep

```bash
python experiments/run_synthetic_sweep.py --seeds 5    # 7 skewness levels x 5 seeds (ML-10M base)
python experiments/analyze_synthetic.py                # level means, exact permutation tests, Holm
```

`src/synthetic.py` contains the order-preserving rating remapping and the decile
grouping. The correlations of Table S17 are computed over the seven level means
(exact two-sided permutation p-values over all 5,040 orderings, Holm adjustment over
the nine relationships), not over the 35 runs. As stated in S5, the sweep uses the
same-fold protocol, so its downstream quantities (iterations, deviation, RMSE change)
are in-sample.

### Supplementary Section S6: in-sample same-fold experiments

These drivers produced the results of the original submission. They tune and
evaluate on the same fold, and the Supplementary Information keeps them only as
in-sample upper bounds (Section S6). No number in the main text comes from them.

| Supplementary S6 item | Command |
|---|---|
| Same-fold gap reduction by cutoff (Table S18) | `python experiments/run_cutoffs.py --dataset all` |
| Same-fold result at K=20 | `python experiments/run_main.py --dataset all` |
| Re-ranking and monotone baselines | `python experiments/run_baselines.py --dataset ml-10m` |
| Group thresholds | `python experiments/run_threshold.py --dataset all` |
| Latent dimension | `python experiments/run_latent_sweep.py --dataset all` |
| Seed reliability (20 seeds) | `python experiments/run_seeds.py --dataset all --n_seeds 20` |
| Earlier validation-to-test study (superseded by `run_revision.py`) | `python experiments/run_valtest.py --dataset all` |

Notes:

- **Cutoffs / groups.** Evaluation is anchored at K=20 with sweeps over
  {5,10,20,50,100}. Harsh/generous groups use positivity thresholds (0.2, 0.8),
  defined on the raw training frame before the item filter.
- **Seeds.** The leakage-free runs use MF seeds 0-4 on a fixed split. The
  same-fold reliability study of S6 uses 20 seeds (`run_seeds.py --n_seeds 20`),
  and the synthetic sweep uses 5 seeds per skew level.
- **Compute.** ISC tuning evaluates full-ranking Recall@K at every iteration, so
  large runs (ML-10M/Books at high K) are compute-heavy; this matches the
  evaluation protocol in the paper. A CUDA or Apple-MPS device is used
  automatically when available.
- **Determinism.** Seeds are fixed per run; exact figures can still vary slightly
  with hardware/BLAS and PyTorch versions.

## Method summary

For user `u`, item `i`, biased MF predicts `r = mu + b_u + b_i + p_u . q_i`.
ISC replaces the interaction term with `gamma_g(u) * (p_u . q_i)` and tunes
`(gamma_H, gamma_G)` on the validation fold by an anti-symmetric sign update:

```
alpha = 0.0199                       # = gamma_lr * (1 + lam_mult) in src/isc.py
repeat:  s = sign(Recall_H - Recall_G)            # validation fold, cutoff K
         gamma_H *= (1 + alpha*s);  gamma_G /= (1 + alpha*s)
until |gap| <= eps = max(0.2 * |gap_baseline|, 1e-4)
fail if 500 iterations pass or any gamma leaves [1/5, 5]  -> fallback gamma = 1
```

The update keeps `gamma_H * gamma_G = 1`; with the cap of 5 a capped run needs at
least 82 iterations (81 if gamma_H shrinks). `src/isc.py` still computes a legacy
`lambda_max`, but it cancels from the step size and has no effect on the update.

## License

MIT — see `LICENSE`.
