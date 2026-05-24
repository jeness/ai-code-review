"""ICONIP revision: honest classifier experiment.

Predict reviewer's habituation phase ("late" half of their sequence vs "early" half)
from sliding-window features over their inline comments. Report whatever F1 we
actually get, no target chasing.

Train + evaluate three models:
  (a) Logistic regression on hand-crafted features
  (b) Logistic regression on hand-crafted + embedding statistics
  (c) Small MLP on hand-crafted + embedding statistics

5-fold cross-validation stratified by reviewer.
"""
from __future__ import annotations
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import precision_score, recall_score, f1_score, accuracy_score
from sklearn.dummy import DummyClassifier

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "results" / "run"
OUT_DIR.mkdir(parents=True, exist_ok=True)

WINDOW = 5
MIN_COMMENTS_PER_REVIEWER = 12  # need at least 2 windows of size 5 + room


def build_windows():
    df = pd.read_parquet(OUT_DIR / "comments_with_features.parquet")
    df = df[df["n_words"] >= 1].reset_index(drop=True)
    emb = np.load(OUT_DIR / "embeddings.npy")
    df["row"] = np.arange(len(df))

    # rank within reviewer by exp_norm (already proportional to time)
    records = []
    for rid, sub in df.groupby("reviewer"):
        sub = sub.sort_values("exp_norm").reset_index(drop=True)
        n = len(sub)
        if n < MIN_COMMENTS_PER_REVIEWER:
            continue
        # half-split label per comment: 0 = early, 1 = late
        label_per_idx = (np.arange(n) >= n / 2).astype(int)
        rows = sub["row"].values
        for i in range(WINDOW - 1, n):
            window_idx = list(range(i - WINDOW + 1, i + 1))
            window_rows = rows[window_idx]
            sub_w = sub.iloc[window_idx]
            label = int(label_per_idx[i])  # whether this latest comment is in late half
            mtld = sub_w["mtld"].mean()
            entropy = sub_w["entropy"].mean()
            tech = sub_w["tech_spec"].mean()
            constr = sub_w["constr"].mean()
            nwords = sub_w["n_words"].mean()
            lgtm = sub_w["lgtm_only"].mean()
            # slopes
            x = np.arange(WINDOW)
            slope_mtld = np.polyfit(x, sub_w["mtld"].values, 1)[0] if not np.isnan(sub_w["mtld"].values).any() else 0.0
            slope_entropy = np.polyfit(x, sub_w["entropy"].values, 1)[0] if not np.isnan(sub_w["entropy"].values).any() else 0.0
            slope_tech = np.polyfit(x, sub_w["tech_spec"].values, 1)[0]
            slope_constr = np.polyfit(x, sub_w["constr"].values, 1)[0]
            # embedding stats: mean cosine to reviewer's first window, mean pairwise dist
            window_emb = emb[window_rows]
            window_emb_n = window_emb / (np.linalg.norm(window_emb, axis=1, keepdims=True) + 1e-12)
            first_window_idx = rows[:WINDOW]
            base_emb = emb[first_window_idx].mean(axis=0)
            base_n = base_emb / (np.linalg.norm(base_emb) + 1e-12)
            cos_to_first = float((window_emb_n @ base_n).mean())
            sims = window_emb_n @ window_emb_n.T
            mean_pair_dist = float(1 - sims[~np.eye(WINDOW, dtype=bool)].mean())
            window_centroid = window_emb.mean(axis=0)
            wc_n = window_centroid / (np.linalg.norm(window_centroid) + 1e-12)
            cos_centroid_to_first = float(wc_n @ base_n)

            records.append({
                "reviewer": rid,
                "label": label,
                "mtld": mtld,
                "entropy": entropy,
                "tech_spec": tech,
                "constr": constr,
                "n_words": nwords,
                "lgtm": lgtm,
                "slope_mtld": slope_mtld,
                "slope_entropy": slope_entropy,
                "slope_tech": slope_tech,
                "slope_constr": slope_constr,
                "cos_to_first": cos_to_first,
                "cos_centroid_to_first": cos_centroid_to_first,
                "mean_pairwise_dist": mean_pair_dist,
            })
    return pd.DataFrame(records)


def evaluate(X: np.ndarray, y: np.ndarray, groups: np.ndarray, model_factory, name: str, n_splits: int = 5):
    gkf = GroupKFold(n_splits=n_splits)
    accs, precs, recs, f1s = [], [], [], []
    for fold, (train_idx, test_idx) in enumerate(gkf.split(X, y, groups=groups)):
        scaler = StandardScaler()
        Xtr = scaler.fit_transform(X[train_idx])
        Xte = scaler.transform(X[test_idx])
        m = model_factory()
        m.fit(Xtr, y[train_idx])
        pred = m.predict(Xte)
        accs.append(accuracy_score(y[test_idx], pred))
        precs.append(precision_score(y[test_idx], pred, zero_division=0))
        recs.append(recall_score(y[test_idx], pred, zero_division=0))
        f1s.append(f1_score(y[test_idx], pred, zero_division=0))
    return {
        "name": name,
        "accuracy": float(np.mean(accs)),
        "precision": float(np.mean(precs)),
        "recall": float(np.mean(recs)),
        "f1": float(np.mean(f1s)),
        "f1_per_fold": [float(x) for x in f1s],
    }


def main():
    print("== building windows ==")
    df = build_windows()
    print(f"windows: {len(df)}, reviewers: {df['reviewer'].nunique()}, label balance: {df['label'].mean():.3f}")
    df.to_csv(OUT_DIR / "classifier_windows.csv", index=False)

    feature_sets = {
        "linguistic_only": ["mtld", "entropy", "tech_spec", "constr", "n_words", "lgtm",
                            "slope_mtld", "slope_entropy", "slope_tech", "slope_constr"],
        "embedding_only": ["cos_to_first", "cos_centroid_to_first", "mean_pairwise_dist"],
        "linguistic_plus_embedding": ["mtld", "entropy", "tech_spec", "constr", "n_words", "lgtm",
                                       "slope_mtld", "slope_entropy", "slope_tech", "slope_constr",
                                       "cos_to_first", "cos_centroid_to_first", "mean_pairwise_dist"],
    }

    y = df["label"].values
    groups = df["reviewer"].values

    # baselines
    base_majority = DummyClassifier(strategy="most_frequent").fit(np.zeros((len(df), 1)), y)
    pred_maj = base_majority.predict(np.zeros((len(df), 1)))
    base_random = DummyClassifier(strategy="stratified", random_state=0).fit(np.zeros((len(df), 1)), y)
    pred_rand = base_random.predict(np.zeros((len(df), 1)))

    results = [
        {"name": "majority_class", "f1": float(f1_score(y, pred_maj, zero_division=0)),
         "precision": float(precision_score(y, pred_maj, zero_division=0)),
         "recall": float(recall_score(y, pred_maj, zero_division=0)),
         "accuracy": float(accuracy_score(y, pred_maj))},
        {"name": "stratified_random", "f1": float(f1_score(y, pred_rand, zero_division=0)),
         "precision": float(precision_score(y, pred_rand, zero_division=0)),
         "recall": float(recall_score(y, pred_rand, zero_division=0)),
         "accuracy": float(accuracy_score(y, pred_rand))},
    ]

    for fs_name, cols in feature_sets.items():
        X = df[cols].fillna(0).values
        for model_name, factory in [
            ("logistic", lambda: LogisticRegression(max_iter=2000, class_weight="balanced", C=1.0)),
            ("mlp_32x16", lambda: MLPClassifier(hidden_layer_sizes=(32, 16), max_iter=500, random_state=0)),
        ]:
            res = evaluate(X, y, groups, factory, name=f"{fs_name}__{model_name}")
            results.append(res)
            print(f"  {res['name']:50s}  acc={res['accuracy']:.3f}  P={res['precision']:.3f}  R={res['recall']:.3f}  F1={res['f1']:.3f}")

    with open(OUT_DIR / "classifier_summary.json", "w") as f:
        json.dump({"label_balance": float(df["label"].mean()),
                   "n_windows": int(len(df)),
                   "n_reviewers": int(df["reviewer"].nunique()),
                   "results": results}, f, indent=2)
    print("\n=== best by F1 ===")
    best = max(results, key=lambda r: r["f1"])
    print(json.dumps(best, indent=2))


if __name__ == "__main__":
    main()
