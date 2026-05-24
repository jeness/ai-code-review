## Quick start

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

bash run_all.sh
```

The script downloads the AIDev tables into `../../data/`, then runs
the full pipeline. All artefacts land in `../results/run/` and
`../figures/`.

## Pipeline (deterministic, reproducible)

| Order | Script | Produces | Used in paper |
|-------|--------|----------|---------------|
| 0 | `00_download_data.py` | `../../data/{pull_request,pr_reviews,pr_review_comments_v2,human_pull_request}.parquet`, `human_pr_reviews_crawled.jsonl` | input data |
| 1 | `01_linguistic_features.py` | `comments_with_features.parquet`, `decile_table_full.json`, `decile_table_long.json`, `decile_table_matched.json`, `linguistic_summary.json`, `bin_features.parquet`, `per_reviewer_early_late.csv` | RQ2 (Table 2; all hand-crafted-metric numbers, Mann–Whitney + Spearman + Bonferroni + within-reviewer Wilcoxon; length-controlled subsets) |
| 2 | `02_embedding_drift.py` | `embeddings.npy`, `embedding_drift_summary.json`, `per_reviewer_embedding_drift.csv`, `embedding_per_decile.csv` | RQ2b (centroid distance, dispersion, PCA drift, k-means, per-reviewer paired Wilcoxon) |
| 3 | `03_behavioral_and_lag.py` | `rq1_pair_df.csv`, `rq1_decile_ar.csv`, `rq1_bin_ar.csv`, `bin_signals.csv`, `rq1_and_lag_summary.json` | RQ1 (Table 1, behavioural drift), RQ3 (Granger + cross-correlation) |
| 4 | `04_classifier.py` | `classifier_windows.csv`, `classifier_summary.json` | RQ4 (Table 4 — every classifier row) |
| 5 | `05_figures.py` | `../figures/fig_decile_ar.pdf`, `fig_lang_null.pdf`, `fig_embedding_drift.pdf`, `fig_classifier.pdf`, `fig_granger.pdf`, `fig_calendar.pdf` | All figures in the paper |

## Claim → script map

| Numeric claim in main.tex | Source |
|---|---|
| `30.5% → 36.6%`, Wilcoxon `p = 8.6e-8`, Cohen's d = 0.25 | `03_behavioral_and_lag.py` → `rq1_and_lag_summary.json::behavioral_rq1` |
| Decile AR shape 27.9 → 42.8 | `03_behavioral_and_lag.py` → `rq1_decile_ar.csv` |
| 400 reviewers / 11,429 reviews; 173 with ≥20 (8,481 reviews); 52 heavy (≥50) | same |
| 10,104 inline comments from 391 repeat reviewers | `01_linguistic_features.py` |
| Table 2 (10 decile rows × 5 columns) | `decile_table_full.json` |
| Spearman MTLD ρ=+0.13 p=0.73, entropy ρ=−0.53 p=0.12, tech-spec ρ=+0.12 p=0.75, constructive ρ=−0.04 p=0.91 | `linguistic_summary.json::spearman_decile_full` |
| Mann-Whitney D1 vs D10 p ∈ {0.54, 0.40, 0.07, 0.18}, Bonferroni-corrected ≥ 0.36 | `linguistic_summary.json::mannwhitney_d1_vs_d10_full`, `bonferroni_corrected_p` |
| Within-reviewer paired Wilcoxon (all p ≥ 0.29; ≈50/50 split) | `linguistic_summary.json::within_reviewer_paired` |
| ≥15-word subset n=4,094; length-band [6,22] n=5,239 | `decile_table_long.json`, `decile_table_matched.json` |
| Embedding centroid distance 0.677 → 0.686, Spearman p=0.26; PCA drift p=0.65; dispersion p=0.53 | `embedding_drift_summary.json::decile_centroid`, `pca_drift`, `within_decile_dispersion` |
| Per-reviewer paired drift 0.444 vs random null 0.330, Wilcoxon p<1e-3 (n=342) | `embedding_drift_summary.json::per_reviewer_paired_centroid` |
| Granger AR → tech_spec p ∈ [9.6e-4, 5.0e-4, 8.1e-4, 1.5e-3]; all other directions p > 0.10 | `rq1_and_lag_summary.json::granger.tech_spec.granger_p_ar_predicts_signal` (and the rest of `granger.*`) |
| Classifier F1: LR linguistic 0.485, MLP linguistic 0.590, LR embedding 0.674, **MLP embedding 0.741**, combined 0.672/0.667 | `classifier_summary.json::results` |
| AR PELT vs linear: ΔBIC = +12.0 favouring linear (R² 0.47 vs 0.37) | `03_behavioral_and_lag.py` → `pelt_summary.json` |

