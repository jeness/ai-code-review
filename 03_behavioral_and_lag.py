"""ICONIP revision: clean RQ1 (behavioral drift) + Granger / lag analysis between
linguistic / embedding signals and the approval-rate signal.

Inputs:
  ../../../data/pr_reviews.parquet
  ../../../data/pull_request.parquet
  ../results/run/comments_with_features.parquet
  ../results/run/embeddings.npy
"""
from __future__ import annotations
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon, spearmanr, mannwhitneyu, pearsonr

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT.parents[0] / "data"
OUT_DIR = ROOT / "results" / "run"
OUT_DIR.mkdir(parents=True, exist_ok=True)

N_BINS = 50
MIN_REVIEWS = 10


def behavioral():
    reviews = pd.read_parquet(DATA_DIR / "pr_reviews.parquet")
    pr = pd.read_parquet(DATA_DIR / "pull_request.parquet")
    hr = reviews[reviews["user_type"] == "User"].copy()
    hr = hr.merge(
        pr[["id", "agent", "created_at"]].rename(columns={"id": "pr_id", "created_at": "pr_created"}),
        on="pr_id", how="left",
    )
    hr["submitted_at"] = pd.to_datetime(hr["submitted_at"])
    hr = hr.sort_values(["user", "submitted_at"])
    hr["seq"] = hr.groupby("user").cumcount() + 1
    hr["appr"] = (hr["state"] == "APPROVED").astype(int)

    rc = hr.groupby("user").size()
    repeat = rc[rc >= MIN_REVIEWS].index
    rd = hr[hr["user"].isin(repeat)].copy()
    rd["exp_norm"] = rd.groupby("user")["seq"].transform(
        lambda x: (x - x.min()) / max(x.max() - x.min(), 1)
    )
    rd["exp_bin"] = (rd["exp_norm"] * (N_BINS - 1e-6)).astype(int)

    # early/late within-reviewer paired
    pair = []
    for user, sub in rd.groupby("user"):
        sub = sub.sort_values("submitted_at")
        n = len(sub)
        mid = n // 2
        early = sub.iloc[:mid]["appr"].mean()
        late = sub.iloc[mid:]["appr"].mean()
        pair.append({"user": user, "n": n, "early": early, "late": late, "delta": late - early})
    pair_df = pd.DataFrame(pair)
    stat, p_w = wilcoxon(pair_df["delta"])
    cohend = pair_df["delta"].mean() / pair_df["delta"].std()

    # decile (n>=20 reviewers cohort)
    heavy20 = rc[rc >= 20].index
    heavy = rd[rd["user"].isin(heavy20)].copy()
    heavy["decile"] = pd.qcut(heavy["exp_norm"], 10, labels=False, duplicates="drop")
    decile_ar = heavy.groupby("decile")["appr"].mean().rename("ar").reset_index()
    decile_ar["decile_label"] = decile_ar["decile"].astype(int) + 1

    # bin-level approval rate (50-bin)
    bin_ar = rd.groupby("exp_bin").agg(n=("appr", "count"), ar=("appr", "mean"), n_uniq=("user", "nunique")).reset_index()

    return rd, pair_df, decile_ar, bin_ar, {
        "n_repeat": int(len(repeat)),
        "n_reviews_repeat": int(len(rd)),
        "n_heavy50": int((rc >= 50).sum()),
        "n_reviewers_decile": int(len(heavy20)),
        "n_reviews_decile": int(len(heavy)),
        "early_mean_ar": float(pair_df["early"].mean()),
        "late_mean_ar": float(pair_df["late"].mean()),
        "delta_mean": float(pair_df["delta"].mean()),
        "frac_more_approving": float((pair_df["delta"] > 0).mean()),
        "frac_less_approving": float((pair_df["delta"] < 0).mean()),
        "wilcoxon_stat": float(stat),
        "wilcoxon_p": float(p_w),
        "cohens_d": float(cohend),
    }


def lag_analysis(bin_signals: pd.DataFrame, max_lag: int = 5):
    """Cross-correlation lag between linguistic signal and approval-rate signal.

    bin_signals: DataFrame with columns 'exp_bin','ar','linguistic_composite','embedding_drift'
    """
    out = {}
    ar = bin_signals["ar"].values
    for col in ["mtld", "entropy", "tech_spec", "constr", "n_words", "linguistic_composite", "embedding_centroid_dist"]:
        if col not in bin_signals.columns:
            continue
        sig = bin_signals[col].values
        # standardize
        a = (ar - ar.mean()) / (ar.std() + 1e-12)
        s = (sig - sig.mean()) / (sig.std() + 1e-12)
        cc = np.array([np.correlate(a[max(0, lag):min(len(a), len(a) + lag)],
                                    s[max(0, -lag):min(len(s), len(s) - lag)])[0] / (len(a) - abs(lag))
                       for lag in range(-max_lag, max_lag + 1)])
        lags = list(range(-max_lag, max_lag + 1))
        peak = lags[int(np.argmax(np.abs(cc)))]
        out[col] = {
            "lags": lags,
            "cross_corr": cc.tolist(),
            "peak_lag": int(peak),
            "peak_value": float(cc[int(np.argmax(np.abs(cc)))]),
            "lag0_value": float(cc[max_lag]),
        }
    return out


def granger(bin_signals: pd.DataFrame, max_lag: int = 4):
    """Bidirectional Granger causality."""
    from statsmodels.tsa.stattools import grangercausalitytests, adfuller
    g = {}
    ar = bin_signals["ar"].values
    for col in ["mtld", "entropy", "tech_spec", "constr", "linguistic_composite", "embedding_centroid_dist"]:
        if col not in bin_signals.columns:
            continue
        sig = bin_signals[col].values
        # check stationarity
        adf_ar = float(adfuller(ar)[1])
        adf_sig = float(adfuller(sig)[1])
        # difference if needed
        ar_d = np.diff(ar)
        sig_d = np.diff(sig)
        # forward: does linguistic predict approval?
        try:
            res_fwd = grangercausalitytests(np.column_stack([ar_d, sig_d]), maxlag=max_lag, verbose=False)
            f_fwd = {f"lag{k}": float(v[0]["ssr_chi2test"][1]) for k, v in res_fwd.items()}
        except Exception as e:
            f_fwd = {"err": str(e)}
        try:
            res_rev = grangercausalitytests(np.column_stack([sig_d, ar_d]), maxlag=max_lag, verbose=False)
            f_rev = {f"lag{k}": float(v[0]["ssr_chi2test"][1]) for k, v in res_rev.items()}
        except Exception as e:
            f_rev = {"err": str(e)}
        g[col] = {
            "adf_pvalue_ar": adf_ar,
            "adf_pvalue_signal": adf_sig,
            "granger_p_signal_predicts_ar": f_fwd,
            "granger_p_ar_predicts_signal": f_rev,
        }
    return g


def main():
    rd, pair_df, decile_ar, bin_ar, beh = behavioral()
    print("== BEHAVIORAL (RQ1) ==")
    print(json.dumps(beh, indent=2))
    print(decile_ar.to_string(index=False))
    pair_df.to_csv(OUT_DIR / "rq1_pair_df.csv", index=False)
    decile_ar.to_csv(OUT_DIR / "rq1_decile_ar.csv", index=False)
    bin_ar.to_csv(OUT_DIR / "rq1_bin_ar.csv", index=False)

    # ---- bin-level linguistic + embedding signals (joined to bin_ar) ----
    print("\n== BUILDING BIN SIGNALS ==")
    cm = pd.read_parquet(OUT_DIR / "comments_with_features.parquet")
    cm = cm[cm["n_words"] >= 1].reset_index(drop=True)
    emb = np.load(OUT_DIR / "embeddings.npy")

    # We need the same 50-bin indexing. Comments inherit `exp_bin` already.
    # Compute centroid distance to D1-bin centroid (bin 0) per comment
    bin0_idx = cm[cm["exp_bin"] == 0].index.values
    if len(bin0_idx) == 0:
        # fall back: use first non-empty bin
        bin0_idx = cm[cm["exp_bin"] == cm["exp_bin"].min()].index.values
    base_centroid = emb[bin0_idx].mean(axis=0)
    base_n = base_centroid / (np.linalg.norm(base_centroid) + 1e-12)
    emb_n = emb / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-12)
    cm["cos_to_base"] = emb_n @ base_n
    cm["embedding_centroid_dist"] = 1 - cm["cos_to_base"]

    bin_lin = cm.groupby("exp_bin").agg(
        mtld=("mtld", "mean"),
        entropy=("entropy", "mean"),
        tech_spec=("tech_spec", "mean"),
        constr=("constr", "mean"),
        n_words=("n_words", "mean"),
        embedding_centroid_dist=("embedding_centroid_dist", "mean"),
        n_comments=("body", "count"),
    ).reset_index()

    # min-max normalize each column for composite (only rows with n_comments >= 30 are kept)
    bin_lin = bin_lin[bin_lin["n_comments"] >= 30].copy()
    composite = pd.DataFrame()
    for col in ["mtld", "entropy", "tech_spec", "constr"]:
        s = bin_lin[col]
        composite[col] = (s - s.min()) / (s.max() - s.min() + 1e-12)
    bin_lin["linguistic_composite"] = composite.mean(axis=1)

    bin_signals = bin_ar.merge(bin_lin, on="exp_bin", how="inner")
    bin_signals.to_csv(OUT_DIR / "bin_signals.csv", index=False)
    print(bin_signals[["exp_bin", "n", "ar", "mtld", "entropy", "tech_spec", "constr",
                       "linguistic_composite", "embedding_centroid_dist"]].to_string(index=False))

    # ---- correlations & Granger ----
    print("\n== CONCURRENT (lag-0) PEARSON ==")
    rec = {}
    for col in ["mtld", "entropy", "tech_spec", "constr", "n_words", "linguistic_composite", "embedding_centroid_dist"]:
        r, p = pearsonr(bin_signals["ar"], bin_signals[col])
        rec[col] = {"pearson_r": float(r), "p": float(p)}
    print(json.dumps(rec, indent=2))

    print("\n== CROSS-CORRELATION LAG (signal_lag vs ar_now) ==")
    cc = lag_analysis(bin_signals, max_lag=5)
    print(json.dumps({k: {"peak_lag": v["peak_lag"], "peak_value": v["peak_value"], "lag0_value": v["lag0_value"]}
                      for k, v in cc.items()}, indent=2))

    print("\n== GRANGER ==")
    g = granger(bin_signals, max_lag=4)
    print(json.dumps(g, indent=2))

    summary = {
        "behavioral_rq1": beh,
        "decile_ar": decile_ar.to_dict(orient="records"),
        "bin_signals_n": int(len(bin_signals)),
        "concurrent_pearson_with_ar": rec,
        "cross_correlation": cc,
        "granger": g,
    }
    with open(OUT_DIR / "rq1_and_lag_summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)
    print("\nsaved.")


if __name__ == "__main__":
    main()
