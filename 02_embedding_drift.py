"""ICONIP revision: representation-level drift via sentence-transformer embeddings.

For each repeat-reviewer human inline comment we compute an all-MiniLM-L6-v2
embedding. We then test for representation drift across reviewer-experience
deciles using:

  (1) cosine distance from each comment to the D1 (earliest-experience) centroid
  (2) within-decile dispersion (mean pairwise distance)
  (3) PCA top-2 projection means per decile (does the centroid move?)
  (4) k-means cluster assignment distribution per decile (chi-square)
  (5) per-reviewer paired test on early-vs-late comment centroids

Outputs:
  embedding_drift_summary.json
  embedding_per_decile.csv
  embedding_perplexity_per_bin.csv
"""
from __future__ import annotations
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon, chi2_contingency, spearmanr, mannwhitneyu

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "results" / "run"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def load_comments() -> pd.DataFrame:
    df = pd.read_parquet(OUT_DIR / "comments_with_features.parquet")
    df = df[df["n_words"] >= 1].copy()  # drop empty bodies
    df = df.reset_index(drop=True)
    return df


def cosine(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if a.ndim == 1:
        a = a[None, :]
    if b.ndim == 1:
        b = b[None, :]
    a_n = a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-12)
    b_n = b / (np.linalg.norm(b, axis=1, keepdims=True) + 1e-12)
    return a_n @ b_n.T


def main():
    df = load_comments()
    print(f"comments: {len(df)}, reviewers: {df['reviewer'].nunique()}")
    df["decile"] = pd.qcut(df["exp_norm"], 10, labels=False, duplicates="drop").astype(int)

    print("== loading sentence transformer ==")
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(MODEL_NAME)
    bodies = df["body"].astype(str).str.slice(0, 1024).tolist()
    print(f"encoding {len(bodies)} comments (CPU, will take a few minutes)...")
    emb = model.encode(bodies, batch_size=64, show_progress_bar=False, convert_to_numpy=True)
    print("embedding shape:", emb.shape)
    np.save(OUT_DIR / "embeddings.npy", emb)

    # (1) per-decile cosine distance to D1 centroid
    d1_mask = df["decile"] == 0
    d1_centroid = emb[d1_mask].mean(axis=0)
    cos_to_d1 = (cosine(emb, d1_centroid).ravel())
    df["cos_to_d1"] = cos_to_d1

    decile_summary = df.groupby("decile").agg(
        n=("body", "count"),
        cos_mean=("cos_to_d1", "mean"),
        cos_std=("cos_to_d1", "std"),
    )
    decile_summary["cos_dist_to_d1"] = 1 - decile_summary["cos_mean"]
    print(decile_summary)

    rho_cos, p_cos = spearmanr(decile_summary.index, decile_summary["cos_dist_to_d1"])
    mw_d1_d10 = mannwhitneyu(
        df[df["decile"] == 0]["cos_to_d1"],
        df[df["decile"] == 9]["cos_to_d1"],
        alternative="two-sided",
    )

    # (2) within-decile dispersion: mean pairwise (1 - cos)
    print("== within-decile dispersion ==")
    dispersion = []
    rng = np.random.default_rng(0)
    for d in sorted(df["decile"].unique()):
        idx = df[df["decile"] == d].index.values
        if len(idx) < 50:
            continue
        sample = rng.choice(idx, size=min(500, len(idx)), replace=False)
        sub = emb[sample]
        sub_n = sub / (np.linalg.norm(sub, axis=1, keepdims=True) + 1e-12)
        sims = sub_n @ sub_n.T
        # remove diagonal
        n = sims.shape[0]
        mask = ~np.eye(n, dtype=bool)
        mean_dist = 1 - sims[mask].mean()
        dispersion.append({"decile": int(d), "n_sample": int(n), "mean_pairwise_dist": float(mean_dist)})
    disp_df = pd.DataFrame(dispersion)
    print(disp_df)
    rho_disp, p_disp = spearmanr(disp_df["decile"], disp_df["mean_pairwise_dist"])

    # (3) PCA-2 means
    print("== PCA-2 ==")
    from sklearn.decomposition import PCA
    pca = PCA(n_components=2, random_state=0)
    pcs = pca.fit_transform(emb)
    df["pc1"] = pcs[:, 0]
    df["pc2"] = pcs[:, 1]
    pc_means = df.groupby("decile").agg(pc1_mean=("pc1", "mean"), pc2_mean=("pc2", "mean"), n=("pc1", "count")).reset_index()
    print(pc_means)
    # absolute drift in PC space from D1 centroid
    base = pc_means.iloc[0][["pc1_mean", "pc2_mean"]].values
    pc_means["drift"] = np.linalg.norm(pc_means[["pc1_mean", "pc2_mean"]].values - base, axis=1)
    rho_drift, p_drift = spearmanr(pc_means["decile"], pc_means["drift"])

    # (4) cluster assignment distribution per decile
    print("== k-means k=8 ==")
    from sklearn.cluster import MiniBatchKMeans
    km = MiniBatchKMeans(n_clusters=8, random_state=0, n_init=10, batch_size=512)
    df["cluster"] = km.fit_predict(emb)
    contingency = pd.crosstab(df["decile"], df["cluster"])
    chi2, p_chi, dof, _ = chi2_contingency(contingency.values)

    # cluster assignment entropy per decile
    cluster_entropy = []
    for d, sub in df.groupby("decile"):
        p = sub["cluster"].value_counts(normalize=True)
        H = -(p * np.log2(p + 1e-12)).sum()
        cluster_entropy.append({"decile": int(d), "entropy_bits": float(H), "n": int(len(sub))})
    ce_df = pd.DataFrame(cluster_entropy)
    rho_ce, p_ce = spearmanr(ce_df["decile"], ce_df["entropy_bits"])

    # (5) per-reviewer paired centroid distance (early vs late)
    print("== per-reviewer paired centroid drift ==")
    pair_records = []
    df_idx_aligned = df.reset_index(drop=False).rename(columns={"index": "row"})
    for rid, sub in df_idx_aligned.groupby("reviewer"):
        sub = sub.sort_values("exp_norm")
        if len(sub) < 6:
            continue
        mid = len(sub) // 2
        a_idx = sub["row"].iloc[:mid].to_numpy()
        b_idx = sub["row"].iloc[mid:].to_numpy()
        ea = emb[a_idx].mean(axis=0)
        la = emb[b_idx].mean(axis=0)
        cosd = float(1 - cosine(ea, la).ravel()[0])
        # also compute reviewer baseline: random split null
        rng_local = np.random.default_rng(int(hash(rid)) & 0xFFFFFFFF)
        all_idx = sub["row"].to_numpy().copy()
        rng_local.shuffle(all_idx)
        a2 = all_idx[:mid]
        b2 = all_idx[mid:]
        random_drift = float(1 - cosine(emb[a2].mean(axis=0), emb[b2].mean(axis=0)).ravel()[0])
        pair_records.append({"reviewer": rid, "n": int(len(sub)), "drift": cosd, "random_null_drift": random_drift})
    pair_df = pd.DataFrame(pair_records)
    pair_df.to_csv(OUT_DIR / "per_reviewer_embedding_drift.csv", index=False)
    if len(pair_df):
        diffs = (pair_df["drift"] - pair_df["random_null_drift"]).dropna()
        try:
            stat, p_pair = wilcoxon(diffs)
        except ValueError:
            stat, p_pair = float("nan"), float("nan")
    else:
        stat, p_pair = float("nan"), float("nan")

    summary = {
        "n_comments": int(len(df)),
        "n_reviewers": int(df["reviewer"].nunique()),
        "model": MODEL_NAME,
        "decile_centroid": {
            "rows": decile_summary.reset_index().to_dict(orient="records"),
            "spearman": {"rho": float(rho_cos), "p": float(p_cos)},
            "mannwhitney_d1_d10": {"u": float(mw_d1_d10.statistic), "p": float(mw_d1_d10.pvalue)},
        },
        "within_decile_dispersion": {
            "rows": disp_df.to_dict(orient="records"),
            "spearman": {"rho": float(rho_disp), "p": float(p_disp)},
        },
        "pca_drift": {
            "rows": pc_means.to_dict(orient="records"),
            "spearman_drift_vs_decile": {"rho": float(rho_drift), "p": float(p_drift)},
        },
        "cluster_assignment": {
            "contingency": contingency.values.tolist(),
            "chi2": float(chi2),
            "dof": int(dof),
            "p": float(p_chi),
            "cluster_entropy_per_decile": ce_df.to_dict(orient="records"),
            "spearman_entropy_vs_decile": {"rho": float(rho_ce), "p": float(p_ce)},
        },
        "per_reviewer_paired_centroid": {
            "n_reviewers": int(len(pair_df)),
            "mean_drift": float(pair_df["drift"].mean()) if len(pair_df) else None,
            "mean_null_drift": float(pair_df["random_null_drift"].mean()) if len(pair_df) else None,
            "wilcoxon_real_vs_null": {"stat": float(stat), "p": float(p_pair)},
        },
    }
    with open(OUT_DIR / "embedding_drift_summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)
    decile_summary.reset_index().to_csv(OUT_DIR / "embedding_per_decile.csv", index=False)

    print("\n=== embedding drift summary ===")
    print(json.dumps({
        "spearman_centroid_dist": summary["decile_centroid"]["spearman"],
        "mw_d1_d10_centroid": summary["decile_centroid"]["mannwhitney_d1_d10"],
        "spearman_dispersion": summary["within_decile_dispersion"]["spearman"],
        "spearman_pca_drift": summary["pca_drift"]["spearman_drift_vs_decile"],
        "chi2_cluster": summary["cluster_assignment"]["chi2"],
        "p_chi2_cluster": summary["cluster_assignment"]["p"],
        "spearman_cluster_entropy": summary["cluster_assignment"]["spearman_entropy_vs_decile"],
        "per_reviewer_paired_p": summary["per_reviewer_paired_centroid"]["wilcoxon_real_vs_null"],
        "mean_real_drift": summary["per_reviewer_paired_centroid"]["mean_drift"],
        "mean_null_drift": summary["per_reviewer_paired_centroid"]["mean_null_drift"],
    }, indent=2, default=str))


if __name__ == "__main__":
    main()
