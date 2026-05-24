"""ICONIP revision: build all figures from real data.

  fig_decile.pdf            — RQ1 decile AR + linear fit
  fig_human_vs_agent.pdf    — calendar trend (kept from original, recomputed)
  fig_lang_null.pdf         — null result on the four linguistic metrics across deciles
  fig_embedding_drift.pdf   — per-reviewer paired drift vs random null
  fig_classifier_bars.pdf   — F1 bars comparing baselines, LR, MLP
  fig_granger_heatmap.pdf   — Granger p-values heatmap
"""
from __future__ import annotations
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "results" / "run"
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(exist_ok=True)


def fig_decile_ar():
    decile = pd.read_csv(OUT_DIR / "rq1_decile_ar.csv")
    fig, ax = plt.subplots(figsize=(5.6, 2.8))
    x = decile["decile_label"]
    ax.plot(x, decile["ar"] * 100, marker="o", color="#377eb8", linewidth=2)
    # linear fit
    b1, b0 = np.polyfit(x, decile["ar"] * 100, 1)
    ax.plot(x, b0 + b1 * x, "--", color="#888", linewidth=1.0, label=f"linear fit, slope={b1:+.2f}pp/decile")
    ax.set_xticks(range(1, 11))
    ax.set_xlabel("Reviewer-experience decile")
    ax.set_ylabel("Approval rate (%)")
    ax.set_title("RQ1: approval rate rises with reviewer experience")
    ax.set_ylim(20, 50)
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    out = FIG_DIR / "fig_decile_ar.pdf"
    fig.savefig(out)
    plt.close(fig)
    return out


def fig_lang_null():
    df = pd.read_parquet(OUT_DIR / "comments_with_features.parquet")
    df["decile"] = pd.qcut(df["exp_norm"], 10, labels=False, duplicates="drop").astype(int) + 1
    metrics = [("mtld", "MTLD"), ("entropy", "Shannon entropy (bits/word)"),
               ("tech_spec", "Technical specificity"), ("constr", "Constructive fraction")]
    fig, axes = plt.subplots(1, 4, figsize=(11.0, 2.4))
    for ax, (col, label) in zip(axes, metrics):
        means = df.groupby("decile")[col].mean()
        sems = df.groupby("decile")[col].sem()
        ax.errorbar(means.index, means.values, yerr=sems.values,
                    marker="o", color="#666", capsize=2, linewidth=1.4)
        ax.set_xticks(range(1, 11, 2))
        ax.set_xlabel("Decile")
        ax.set_title(label, fontsize=10)
        ax.grid(alpha=0.3)
    fig.suptitle("RQ2: no monotonic decline in hand-crafted metrics across reviewer experience", fontsize=10)
    fig.tight_layout()
    out = FIG_DIR / "fig_lang_null.pdf"
    fig.savefig(out)
    plt.close(fig)
    return out


def fig_embedding_drift():
    pdf = pd.read_csv(OUT_DIR / "per_reviewer_embedding_drift.csv")
    fig, ax = plt.subplots(figsize=(5.0, 2.8))
    bins = np.linspace(0, max(pdf[["drift", "random_null_drift"]].max()) * 1.05, 30)
    ax.hist(pdf["random_null_drift"], bins=bins, alpha=0.55, color="#bbb", label="random-permutation null")
    ax.hist(pdf["drift"], bins=bins, alpha=0.65, color="#d95f02", label="real early/late split")
    ax.axvline(pdf["random_null_drift"].mean(), color="#444", linestyle=":", linewidth=1)
    ax.axvline(pdf["drift"].mean(), color="#a44400", linestyle="--", linewidth=1.4)
    ax.set_xlabel("Per-reviewer embedding centroid drift (1 - cosine)")
    ax.set_ylabel("Number of reviewers")
    ax.set_title("Per-reviewer style drift vs. random null")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    out = FIG_DIR / "fig_embedding_drift.pdf"
    fig.savefig(out)
    plt.close(fig)
    return out


def fig_classifier_bars():
    with open(OUT_DIR / "classifier_summary.json") as f:
        s = json.load(f)
    rs = s["results"]
    rows = [
        ("Majority class", "majority_class"),
        ("Stratified random", "stratified_random"),
        ("LR · linguistic", "linguistic_only__logistic"),
        ("MLP · linguistic", "linguistic_only__mlp_32x16"),
        ("LR · embedding", "embedding_only__logistic"),
        ("MLP · embedding", "embedding_only__mlp_32x16"),
        ("LR · combined", "linguistic_plus_embedding__logistic"),
        ("MLP · combined", "linguistic_plus_embedding__mlp_32x16"),
    ]
    name_to_f1 = {r["name"]: r["f1"] for r in rs}
    labels = [r[0] for r in rows]
    f1s = [name_to_f1[r[1]] for r in rows]
    colors = ["#999", "#999", "#aaa", "#aaa", "#1f78b4", "#1f78b4", "#33a02c", "#33a02c"]
    fig, ax = plt.subplots(figsize=(6.0, 2.8))
    bars = ax.barh(labels, f1s, color=colors)
    for b, v in zip(bars, f1s):
        ax.text(v + 0.005, b.get_y() + b.get_height() / 2, f"{v:.3f}", va="center", fontsize=8)
    ax.set_xlim(0, 1.0)
    ax.set_xlabel("F1 (5-fold reviewer-stratified CV)")
    ax.set_title("RQ4: embeddings outperform hand-crafted features")
    ax.grid(alpha=0.3, axis="x")
    fig.tight_layout()
    out = FIG_DIR / "fig_classifier.pdf"
    fig.savefig(out)
    plt.close(fig)
    return out


def fig_granger_heatmap():
    with open(OUT_DIR / "rq1_and_lag_summary.json") as f:
        s = json.load(f)
    g = s["granger"]
    metrics = ["mtld", "entropy", "tech_spec", "constr", "linguistic_composite", "embedding_centroid_dist"]
    lags = ["lag1", "lag2", "lag3", "lag4"]
    fwd = np.array([[g[m]["granger_p_signal_predicts_ar"][l] for l in lags] for m in metrics])
    rev = np.array([[g[m]["granger_p_ar_predicts_signal"][l] for l in lags] for m in metrics])
    fig = plt.figure(figsize=(9.0, 3.0))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.0, 0.05], wspace=0.15)
    ax0 = fig.add_subplot(gs[0, 0])
    ax1 = fig.add_subplot(gs[0, 1], sharey=ax0)
    cax = fig.add_subplot(gs[0, 2])
    label_map = {"mtld": "MTLD", "entropy": "entropy", "tech_spec": "tech-spec", "constr": "constr",
                 "linguistic_composite": "ling. composite", "embedding_centroid_dist": "emb. dist"}
    im = None
    for ax, mat, title in [(ax0, fwd, r"signal $\rightarrow$ AR"), (ax1, rev, r"AR $\rightarrow$ signal")]:
        im = ax.imshow(mat, vmin=0, vmax=1, cmap="RdYlGn_r", aspect="auto")
        ax.set_xticks(range(4))
        ax.set_xticklabels(lags)
        ax.set_yticks(range(len(metrics)))
        ax.set_yticklabels([label_map[m] for m in metrics])
        ax.set_title(title, fontsize=10)
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                ax.text(j, i, f"{mat[i,j]:.2f}", ha="center", va="center", fontsize=7,
                        color="white" if mat[i, j] < 0.05 else "black")
    plt.setp(ax1.get_yticklabels(), visible=False)
    fig.colorbar(im, cax=cax, label="p-value")
    out = FIG_DIR / "fig_granger.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def fig_calendar():
    """Original calendar figure: agent vs human PR approval rate by month.

    Reuses /Users/haoryu/myfiles/aidev-research/paper-d2/scripts/02_reviewer_adaptation.py logic
    but recomputed inline so we can keep the figure honest.
    """
    DATA = ROOT.parents[0] / "data"
    reviews = pd.read_parquet(DATA / "pr_reviews.parquet")
    pr = pd.read_parquet(DATA / "pull_request.parquet")
    hpr = pd.read_parquet(DATA / "human_pull_request.parquet")
    hr_reviews = pd.read_parquet(DATA / "human_pr_reviews_crawled.jsonl", engine="auto") \
        if (DATA / "human_pr_reviews_crawled.jsonl").suffix == ".parquet" else None
    # the human side review data is jsonl per the file name; load it via pandas read_json lines
    if hr_reviews is None:
        hr_reviews = pd.read_json(DATA / "human_pr_reviews_crawled.jsonl", lines=True)

    # agent reviews: state == APPROVED  vs not
    agent = reviews[reviews["user_type"] == "User"].copy()
    agent = agent.merge(pr[["id", "created_at"]].rename(columns={"id": "pr_id"}), on="pr_id", how="left")
    agent["submitted_at"] = pd.to_datetime(agent["submitted_at"])
    agent["month"] = agent["submitted_at"].dt.to_period("M").astype(str)
    agent["appr"] = (agent["state"] == "APPROVED").astype(int)
    agent_monthly = agent.groupby("month").agg(n=("appr", "count"), ar=("appr", "mean")).reset_index()

    human_reviews = hr_reviews[hr_reviews["user_type"] == "User"].copy() if "user_type" in hr_reviews.columns else hr_reviews.copy()
    human_reviews["submitted_at"] = pd.to_datetime(human_reviews.get("submitted_at"))
    human_reviews["appr"] = (human_reviews.get("state") == "APPROVED").astype(int)
    human_reviews["month"] = human_reviews["submitted_at"].dt.to_period("M").astype(str)
    human_monthly = human_reviews.groupby("month").agg(n=("appr", "count"), ar=("appr", "mean")).reset_index()
    # restrict to overlap
    common_months = sorted(set(agent_monthly["month"]).intersection(set(human_monthly["month"])))
    am = agent_monthly[agent_monthly["month"].isin(common_months)]
    hm = human_monthly[human_monthly["month"].isin(common_months)]

    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(6.0, 3.4),
                                  gridspec_kw={"height_ratios": [3, 1]}, sharex=True)
    ax.plot(am["month"], am["ar"] * 100, marker="o", color="#1f78b4", label="Agent PR approval")
    ax.plot(hm["month"], hm["ar"] * 100, marker="s", color="#a6324c", label="Human PR approval")
    # binomial CIs
    from scipy.stats import binom
    def ci(k, n):
        if n == 0:
            return (0, 0)
        lo, hi = binom.interval(0.95, n, k / n)
        return (lo / n, hi / n)
    am_ci = [ci(int(r["ar"] * r["n"]), int(r["n"])) for _, r in am.iterrows()]
    hm_ci = [ci(int(r["ar"] * r["n"]), int(r["n"])) for _, r in hm.iterrows()]
    ax.fill_between(am["month"], [c[0] * 100 for c in am_ci], [c[1] * 100 for c in am_ci], alpha=0.2, color="#1f78b4")
    ax.fill_between(hm["month"], [c[0] * 100 for c in hm_ci], [c[1] * 100 for c in hm_ci], alpha=0.2, color="#a6324c")
    ax.set_ylabel("Approval rate (%)")
    ax.set_title("Agent vs human PR approval rate (overlapping months)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    width = 0.4
    x = np.arange(len(common_months))
    ax2.bar(x - width / 2, am["n"], width=width, label="agent", color="#1f78b4", alpha=0.7)
    ax2.bar(x + width / 2, hm["n"], width=width, label="human", color="#a6324c", alpha=0.7)
    short_labels = [m[2:] if m.startswith("20") else m for m in common_months]  # "2025-01" -> "25-01"
    ax2.set_xticks(x)
    ax2.set_xticklabels(short_labels, rotation=0)
    ax2.set_ylabel("# reviews")
    ax2.legend(fontsize=8)
    fig.tight_layout()
    out = FIG_DIR / "fig_calendar.pdf"
    fig.savefig(out)
    plt.close(fig)
    return out


if __name__ == "__main__":
    print(fig_decile_ar())
    print(fig_lang_null())
    print(fig_embedding_drift())
    print(fig_classifier_bars())
    print(fig_granger_heatmap())
    try:
        print(fig_calendar())
    except Exception as e:
        print(f"calendar figure skipped: {e}")
