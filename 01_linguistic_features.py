"""ICONIP revision: compute linguistic features per comment, decile aggregation,
and the length-controlled robustness analysis (>=15-word subset).

Inputs:
  ../../../data/pr_review_comments_v2.parquet
  ../../../data/pr_reviews.parquet
  ../../../data/pull_request.parquet

Outputs (written under ../results/run/):
  comments_with_features.parquet     # per-comment features + experience index
  bin_features.parquet               # per-bin (50-bin) aggregated features
  decile_table_full.json
  decile_table_long.json             # >=15 word subset (length-controlled)
  decile_table_matched.json          # length-stratified matched subset
"""

from __future__ import annotations
import json
import math
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, spearmanr

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT.parents[0] / "data"
OUT_DIR = ROOT / "results" / "run"
OUT_DIR.mkdir(parents=True, exist_ok=True)

N_BINS = 50
MIN_REVIEWS = 10

CAMEL_RE = re.compile(r"\b[a-z]+(?:[A-Z][a-z]+)+\b")
SNAKE_RE = re.compile(r"\b[a-z]+_[a-z][a-z_]*\b")
PATH_RE = re.compile(r"[\w\-./]+\.(?:py|js|ts|jsx|tsx|java|go|rs|rb|cpp|cc|c|h|hpp|cs|php|swift|kt|md|yaml|yml|json|sh)\b", re.I)
LINE_RE = re.compile(r"\bline\s+\d+\b", re.I)
CODE_INLINE_RE = re.compile(r"`[^`\n]+`")
CODE_BLOCK_RE = re.compile(r"```.*?```", re.DOTALL)
WORD_RE = re.compile(r"[A-Za-z][A-Za-z0-9_'-]*")

ACTION_VERBS = {
    "should", "must", "need", "needs", "consider", "use", "add", "remove",
    "rename", "extract", "refactor", "fix", "replace", "avoid", "prefer",
    "change", "move", "split", "rewrite", "simplify", "ensure", "validate",
    "wrap", "guard", "throw", "log", "check", "test", "cover", "include",
}

LGTM_PATTERNS = re.compile(
    r"^(?:lgtm|looks good|looks fine|fine|sgtm|ok|okay|👍|\+1|done|nit|approved|sounds good|nice)[!.\s]*$",
    re.I,
)


def mtld(tokens: list[str], threshold: float = 0.72) -> float:
    """Length-independent lexical diversity (McCarthy & Jarvis, 2010)."""
    if len(tokens) < 5:
        return float("nan")

    def factor_count(seq):
        types = set()
        token_count = 0
        factors = 0.0
        for tok in seq:
            types.add(tok)
            token_count += 1
            ttr = len(types) / token_count
            if ttr <= threshold:
                factors += 1.0
                types = set()
                token_count = 0
        if token_count:
            factors += (1.0 - ttr) / (1.0 - threshold)
        return factors if factors else 1.0

    fwd = factor_count(tokens)
    bwd = factor_count(list(reversed(tokens)))
    avg = (len(tokens) / fwd + len(tokens) / bwd) / 2
    return avg


def shannon_entropy(tokens: list[str]) -> float:
    if not tokens:
        return float("nan")
    c = Counter(tokens)
    total = sum(c.values())
    return -sum((n / total) * math.log2(n / total) for n in c.values())


def technical_specificity(text: str, n_words: int) -> float:
    if n_words == 0:
        return 0.0
    hits = (
        len(CAMEL_RE.findall(text))
        + len(SNAKE_RE.findall(text))
        + len(PATH_RE.findall(text))
        + len(LINE_RE.findall(text))
        + len(CODE_INLINE_RE.findall(text))
        + len(CODE_BLOCK_RE.findall(text))
    )
    return hits / n_words


def constructive(text: str, tokens_lower: list[str]) -> int:
    if any(v in tokens_lower for v in ACTION_VERBS):
        return 1
    if "?" in text:  # questions usually request action
        return 1
    if "```" in text:
        return 1
    return 0


def lgtm_only(text: str) -> int:
    return 1 if LGTM_PATTERNS.match(text.strip()) else 0


def featurize(body: str) -> dict:
    body = body or ""
    tokens = WORD_RE.findall(body)
    n_words = len(tokens)
    tokens_lower = [t.lower() for t in tokens]
    return {
        "n_words": n_words,
        "mtld": mtld(tokens_lower),
        "entropy": shannon_entropy(tokens_lower),
        "tech_spec": technical_specificity(body, n_words),
        "constr": constructive(body, tokens_lower),
        "lgtm_only": lgtm_only(body),
    }


def load_data():
    comments = pd.read_parquet(DATA_DIR / "pr_review_comments_v2.parquet")
    reviews = pd.read_parquet(DATA_DIR / "pr_reviews.parquet")
    pr = pd.read_parquet(DATA_DIR / "pull_request.parquet")

    comments = comments[comments["user_type"] == "User"].copy()
    comments["body"] = comments["body"].fillna("")

    # human reviewer reviews → experience index
    hr = reviews[reviews["user_type"] == "User"].copy()
    hr = hr.merge(
        pr[["id", "agent", "created_at"]].rename(columns={"id": "pr_id", "created_at": "pr_created"}),
        on="pr_id", how="left",
    )
    hr["submitted_at"] = pd.to_datetime(hr["submitted_at"])
    hr = hr.sort_values(["user", "submitted_at"])
    hr["seq"] = hr.groupby("user").cumcount() + 1

    rc = hr.groupby("user").size()
    repeat = rc[rc >= MIN_REVIEWS].index
    hr_repeat = hr[hr["user"].isin(repeat)].copy()
    hr_repeat["exp_norm"] = hr_repeat.groupby("user")["seq"].transform(
        lambda x: (x - x.min()) / max(x.max() - x.min(), 1)
    )
    hr_repeat["exp_bin"] = (hr_repeat["exp_norm"] * (N_BINS - 1e-6)).astype(int)

    # attach experience to inline comments via review id; rename reviewer
    # to avoid collision with comment author column also called `user`
    cm = comments.drop(columns=["user"]).merge(
        hr_repeat[["id", "user", "exp_norm", "exp_bin", "agent", "submitted_at"]].rename(
            columns={"id": "review_id", "user": "reviewer"}
        ),
        left_on="pull_request_review_id", right_on="review_id", how="inner",
    )
    return cm, hr_repeat


def aggregate(df: pd.DataFrame, group_col: str = "decile") -> pd.DataFrame:
    """Aggregate per-comment features into per-bin or per-decile summary."""
    agg = df.groupby(group_col).agg(
        n=("body", "count"),
        mtld=("mtld", "mean"),
        entropy=("entropy", "mean"),
        tech_spec=("tech_spec", "mean"),
        constr=("constr", "mean"),
        lgtm_only=("lgtm_only", "mean"),
        n_words=("n_words", "mean"),
    ).reset_index()
    return agg


def decile_table(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    df = df.copy()
    df["decile"] = pd.qcut(df["exp_norm"], 10, labels=False, duplicates="drop")
    table = aggregate(df, "decile")
    table["decile"] = table["decile"].astype(int) + 1
    # delta + correlations
    summary = {
        "rows": table.to_dict(orient="records"),
        "delta_pct": {
            "mtld": float((table["mtld"].iloc[-1] - table["mtld"].iloc[0]) / table["mtld"].iloc[0] * 100),
            "entropy": float((table["entropy"].iloc[-1] - table["entropy"].iloc[0]) / table["entropy"].iloc[0] * 100),
            "tech_spec": float((table["tech_spec"].iloc[-1] - table["tech_spec"].iloc[0]) / table["tech_spec"].iloc[0] * 100),
            "constr": float((table["constr"].iloc[-1] - table["constr"].iloc[0]) / table["constr"].iloc[0] * 100),
            "n_words": float((table["n_words"].iloc[-1] - table["n_words"].iloc[0]) / table["n_words"].iloc[0] * 100),
        },
    }
    # spearman + Mann-Whitney early/late on per-comment values
    df_early = df[df["decile"] == 0]
    df_late = df[df["decile"] == 9]
    mw = {}
    for col in ["mtld", "entropy", "tech_spec", "constr", "n_words"]:
        a = df_early[col].dropna()
        b = df_late[col].dropna()
        if len(a) > 5 and len(b) > 5:
            stat, p = mannwhitneyu(a, b, alternative="two-sided")
            mw[col] = {"u": float(stat), "p": float(p), "early_mean": float(a.mean()), "late_mean": float(b.mean())}
    summary["mannwhitney_d1_vs_d10"] = mw

    rho_records = {}
    for col in ["mtld", "entropy", "tech_spec", "constr"]:
        rho, p = spearmanr(table["decile"], table[col])
        rho_records[col] = {"rho": float(rho), "p": float(p)}
    summary["spearman_decile"] = rho_records
    return table, summary


def bonferroni(p_values: dict, alpha: float = 0.05) -> dict:
    n = len(p_values)
    return {k: float(min(1.0, v * n)) for k, v in p_values.items()}


def main():
    print("== loading data ==")
    cm, hr_repeat = load_data()
    print("inline comments after merge:", len(cm))
    print("repeat reviewers (≥10):", cm["reviewer"].nunique())

    # --- featurize comments ---
    print("== featurizing per comment ==")
    feats = cm["body"].apply(featurize).apply(pd.Series)
    cm = pd.concat([cm.reset_index(drop=True), feats.reset_index(drop=True)], axis=1)

    # save per-comment features
    out_path = OUT_DIR / "comments_with_features.parquet"
    cm.to_parquet(out_path, index=False)
    print("saved:", out_path)

    # bin-level aggregation (50 bins, used by PELT)
    bin_df = aggregate(cm, "exp_bin")
    bin_df.to_parquet(OUT_DIR / "bin_features.parquet", index=False)
    # write a wide JSON for convenience
    bin_df.to_json(OUT_DIR / "bin_features.json", orient="records", indent=2)

    # full-sample decile table
    print("== full-sample decile table ==")
    full_table, full_summary = decile_table(cm)
    print(full_table.to_string(index=False))
    with open(OUT_DIR / "decile_table_full.json", "w") as f:
        json.dump({"table": full_summary["rows"],
                   "delta_pct": full_summary["delta_pct"],
                   "mannwhitney_d1_vs_d10": full_summary["mannwhitney_d1_vs_d10"],
                   "spearman_decile": full_summary["spearman_decile"]}, f, indent=2)

    # length-controlled subset (>=15 words)
    print("== >=15 word subset ==")
    long_df = cm[cm["n_words"] >= 15].copy()
    print("  comments:", len(long_df))
    long_table, long_summary = decile_table(long_df)
    print(long_table.to_string(index=False))
    with open(OUT_DIR / "decile_table_long.json", "w") as f:
        json.dump({"table": long_summary["rows"],
                   "delta_pct": long_summary["delta_pct"],
                   "mannwhitney_d1_vs_d10": long_summary["mannwhitney_d1_vs_d10"],
                   "spearman_decile": long_summary["spearman_decile"],
                   "n_comments": int(len(long_df))}, f, indent=2)

    # length-stratified matched subset:
    # take only comments inside the [Q25,Q75] length bucket so length variation is small
    print("== length-stratified subset (median-band) ==")
    q25, q75 = cm["n_words"].quantile([0.25, 0.75])
    band = cm[(cm["n_words"] >= q25) & (cm["n_words"] <= q75)].copy()
    print(f"  band [{q25:.0f}, {q75:.0f}] comments:", len(band))
    band_table, band_summary = decile_table(band)
    print(band_table.to_string(index=False))
    with open(OUT_DIR / "decile_table_matched.json", "w") as f:
        json.dump({"band": [float(q25), float(q75)],
                   "table": band_summary["rows"],
                   "delta_pct": band_summary["delta_pct"],
                   "mannwhitney_d1_vs_d10": band_summary["mannwhitney_d1_vs_d10"],
                   "spearman_decile": band_summary["spearman_decile"],
                   "n_comments": int(len(band))}, f, indent=2)

    # ----- Significance with Bonferroni across the four metrics -----
    raw_p = {k: float(v["p"]) for k, v in full_summary["mannwhitney_d1_vs_d10"].items()}
    bonf = bonferroni(raw_p)

    # ----- Within-reviewer paired analysis: early vs late on per-reviewer means -----
    print("== within-reviewer paired analysis ==")
    pair_records = []
    for rid, sub in cm.groupby("reviewer"):
        if len(sub) < 6:
            continue
        sub = sub.sort_values("exp_norm")
        mid = len(sub) // 2
        a = sub.iloc[:mid]
        b = sub.iloc[mid:]
        rec = {"reviewer": rid, "n": len(sub)}
        for col in ["mtld", "entropy", "tech_spec", "constr", "n_words"]:
            ea = a[col].mean()
            la = b[col].mean()
            rec[f"early_{col}"] = float(ea)
            rec[f"late_{col}"] = float(la)
            rec[f"d_{col}"] = float(la - ea)
        pair_records.append(rec)
    pair_df = pd.DataFrame(pair_records)
    pair_df.to_csv(OUT_DIR / "per_reviewer_early_late.csv", index=False)

    pair_stats = {}
    for col in ["mtld", "entropy", "tech_spec", "constr", "n_words"]:
        deltas = pair_df[f"d_{col}"].dropna()
        if len(deltas) == 0:
            continue
        from scipy.stats import wilcoxon
        try:
            stat, p = wilcoxon(deltas)
        except ValueError:
            stat, p = float("nan"), float("nan")
        pair_stats[col] = {
            "n_reviewers": int(len(deltas)),
            "mean_delta": float(deltas.mean()),
            "median_delta": float(deltas.median()),
            "frac_decline": float((deltas < 0).mean()),
            "frac_no_change": float((deltas == 0).mean()),
            "frac_increase": float((deltas > 0).mean()),
            "wilcoxon_stat": float(stat),
            "wilcoxon_p": float(p),
        }

    # report counts to stdout for the decision log
    summary_out = {
        "n_comments_full": int(len(cm)),
        "n_comments_long": int(len(long_df)),
        "n_comments_band": int(len(band)),
        "n_repeat_reviewers": int(cm["reviewer"].nunique()),
        "delta_full": full_summary["delta_pct"],
        "delta_long": long_summary["delta_pct"],
        "delta_band": band_summary["delta_pct"],
        "spearman_decile_full": full_summary["spearman_decile"],
        "mannwhitney_d1_vs_d10_full": full_summary["mannwhitney_d1_vs_d10"],
        "bonferroni_corrected_p": bonf,
        "within_reviewer_paired": pair_stats,
    }
    with open(OUT_DIR / "linguistic_summary.json", "w") as f:
        json.dump(summary_out, f, indent=2)
    print("\n=== summary written ===")
    print(json.dumps(summary_out, indent=2, default=str))


if __name__ == "__main__":
    main()
