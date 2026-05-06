"""
YCBatch — ML Baselines + Extended Metrics Script
=================================================
Adds:
  1. Classical ML baselines (Logistic Regression, XGBoost, Random Forest)
  2. Additional metrics: AUROC, Precision@10, Brier Score
  3. Bootstrap confidence intervals (95%)
  4. Statistical significance tests (McNemar)
  5. Data contamination check

Run:
    pip install scikit-learn xgboost scipy pandas numpy
    python run_baselines.py

Output: results/baselines_summary.csv
        results/extended_metrics.csv
"""

import os
import json
import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.metrics import (roc_auc_score, average_precision_score,
                             brier_score_loss)
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder

# ── CONFIG ────────────────────────────────────────────────────────────────────

RANDOM_SEED = 42
N_BOOTSTRAP = 1000
RESULTS_DIR = "results"
os.makedirs(RESULTS_DIR, exist_ok=True)

# ── LOAD DATA ─────────────────────────────────────────────────────────────────

def load_dataset(path="ycbatch_dataset.csv", n=500, seed=RANDOM_SEED):
    df = pd.read_csv(path)
    df = df.sample(n, random_state=seed).reset_index(drop=True)
    df["text"] = (
        df["name"].fillna("") + " " +
        df["description"].fillna("") + " " +
        df["industry"].fillna("") + " " +
        df["tags"].fillna("") + " " +
        df["country"].fillna("")
    )
    return df

# ── METRICS ───────────────────────────────────────────────────────────────────

def ndcg_at_k(labels, scores, k=10):
    pairs = sorted(zip(scores, labels), reverse=True)
    dcg   = sum(l / np.log2(i + 2) for i, (_, l) in enumerate(pairs[:k]))
    ideal = sorted(labels, reverse=True)
    idcg  = sum(l / np.log2(i + 2) for i, l in enumerate(ideal[:k]))
    return dcg / idcg if idcg > 0 else 0.0

def ece(labels, confidences, n_bins=10):
    labels = np.array(labels)
    confidences = np.array(confidences)
    bins = np.linspace(0, 1, n_bins + 1)
    ece_val = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (confidences >= lo) & (confidences < hi)
        if mask.sum() == 0:
            continue
        ece_val += mask.sum() * abs(labels[mask].mean() - confidences[mask].mean())
    return ece_val / len(labels)

def precision_at_k(labels, scores, k=10):
    ranked = [l for _, l in sorted(zip(scores, labels), reverse=True)]
    return sum(ranked[:k]) / k

def compute_all_metrics(labels, preds, scores):
    labels = np.array(labels)
    preds  = np.array(preds)
    scores = np.array(scores)
    return {
        "accuracy":      float((preds == labels).mean()),
        "auroc":         float(roc_auc_score(labels, scores)),
        "brier":         float(brier_score_loss(labels, scores)),
        "ndcg@10":       float(ndcg_at_k(labels.tolist(), scores.tolist())),
        "precision@10":  float(precision_at_k(labels.tolist(), scores.tolist())),
        "ece":           float(ece(labels.tolist(), scores.tolist())),
    }

# ── BOOTSTRAP CI ──────────────────────────────────────────────────────────────

def bootstrap_ci(labels, preds, scores, n=N_BOOTSTRAP, seed=RANDOM_SEED):
    rng = np.random.RandomState(seed)
    results = []
    for _ in range(n):
        idx = rng.choice(len(labels), len(labels), replace=True)
        l = labels[idx]; p = preds[idx]; s = scores[idx]
        if len(np.unique(l)) < 2:
            continue
        results.append(compute_all_metrics(l.tolist(), p.tolist(), s.tolist()))
    df = pd.DataFrame(results)
    ci = {}
    for col in df.columns:
        ci[col] = (df[col].quantile(0.025), df[col].quantile(0.975))
    return ci

# ── MCNEMAR TEST ──────────────────────────────────────────────────────────────

def mcnemar_test(preds_a, preds_b, labels):
    """McNemar's test for pairwise comparison of two models."""
    a_right = (np.array(preds_a) == np.array(labels))
    b_right = (np.array(preds_b) == np.array(labels))
    b01 = ((~a_right) & b_right).sum()  # a wrong, b right
    b10 = (a_right & (~b_right)).sum()  # a right, b wrong
    if b01 + b10 == 0:
        return 1.0
    chi2 = (abs(b01 - b10) - 1) ** 2 / (b01 + b10)
    p_val = 1 - stats.chi2.cdf(chi2, df=1)
    return float(p_val)

# ── ML BASELINES ──────────────────────────────────────────────────────────────

def run_ml_baselines(df):
    """Run classical ML baselines with 5-fold CV."""
    X = df["text"].values
    y = df["top_performer"].values

    models = {
        "logistic_regression": Pipeline([
            ("tfidf", TfidfVectorizer(max_features=5000, ngram_range=(1, 2))),
            ("clf",   LogisticRegression(max_iter=1000, random_state=RANDOM_SEED))
        ]),
        "random_forest": Pipeline([
            ("tfidf", TfidfVectorizer(max_features=5000)),
            ("clf",   RandomForestClassifier(n_estimators=200, random_state=RANDOM_SEED))
        ]),
    }

    # Try XGBoost if available
    try:
        from xgboost import XGBClassifier
        models["xgboost"] = Pipeline([
            ("tfidf", TfidfVectorizer(max_features=5000)),
            ("clf",   XGBClassifier(n_estimators=200, random_state=RANDOM_SEED,
                                    eval_metric="logloss", verbosity=0))
        ])
    except ImportError:
        print("XGBoost not installed, skipping.")

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
    results = {}

    for name, model in models.items():
        all_preds, all_scores, all_labels = [], [], []
        for train_idx, test_idx in skf.split(X, y):
            model.fit(X[train_idx], y[train_idx])
            probs = model.predict_proba(X[test_idx])[:, 1]
            preds = (probs >= 0.5).astype(int)
            all_preds.extend(preds.tolist())
            all_scores.extend(probs.tolist())
            all_labels.extend(y[test_idx].tolist())

        metrics = compute_all_metrics(all_labels, all_preds, all_scores)
        ci = bootstrap_ci(
            np.array(all_labels), np.array(all_preds), np.array(all_scores)
        )
        metrics["accuracy_ci"] = f"[{ci['accuracy'][0]:.3f}, {ci['accuracy'][1]:.3f}]"
        metrics["auroc_ci"]    = f"[{ci['auroc'][0]:.3f}, {ci['auroc'][1]:.3f}]"
        metrics["ndcg_ci"]     = f"[{ci['ndcg@10'][0]:.3f}, {ci['ndcg@10'][1]:.3f}]"
        metrics["model"]       = name
        results[name] = {"metrics": metrics, "preds": all_preds,
                         "scores": all_scores, "labels": all_labels}
        print(f"\n{name}:")
        print(f"  Accuracy : {metrics['accuracy']:.3f} {metrics['accuracy_ci']}")
        print(f"  AUROC    : {metrics['auroc']:.3f} {metrics['auroc_ci']}")
        print(f"  NDCG@10  : {metrics['ndcg@10']:.3f} {metrics['ndcg_ci']}")
        print(f"  ECE      : {metrics['ece']:.3f}")
        print(f"  Brier    : {metrics['brier']:.3f}")

    return results

# ── EXTENDED METRICS FOR LLM RESULTS ─────────────────────────────────────────

def extend_llm_results():
    """Load existing LLM predictions and compute extended metrics + CIs."""
    llm_files = {
        "gpt-oss-120b":    "results/gpt-oss-120b_predictions.csv",
        "claude-sonnet":   "results/claude-sonnet_predictions.csv",
        "llama3.1-8b":     "results/llama3.1-8b_predictions.csv",
        "random-baseline": "results/random-baseline_predictions.csv",
    }

    extended = []
    all_preds_dict = {}

    for model, path in llm_files.items():
        if not os.path.exists(path):
            print(f"  Skipping {model} — file not found: {path}")
            continue
        df = pd.read_csv(path)
        labels = df["true_label"].values
        preds  = df["prediction"].values
        scores = df["confidence"].values

        metrics = compute_all_metrics(labels.tolist(), preds.tolist(), scores.tolist())
        ci = bootstrap_ci(labels, preds, scores)

        row = {"model": model}
        row.update(metrics)
        row["accuracy_ci"] = f"[{ci['accuracy'][0]:.3f}, {ci['accuracy'][1]:.3f}]"
        row["auroc_ci"]    = f"[{ci['auroc'][0]:.3f}, {ci['auroc'][1]:.3f}]"
        row["ndcg_ci"]     = f"[{ci['ndcg@10'][0]:.3f}, {ci['ndcg@10'][1]:.3f}]"
        extended.append(row)
        all_preds_dict[model] = {"preds": preds, "labels": labels}

        print(f"\n{model}:")
        print(f"  Accuracy : {metrics['accuracy']:.3f} {row['accuracy_ci']}")
        print(f"  AUROC    : {metrics['auroc']:.3f} {row['auroc_ci']}")
        print(f"  NDCG@10  : {metrics['ndcg@10']:.3f} {row['ndcg_ci']}")
        print(f"  Brier    : {metrics['brier']:.3f}")
        print(f"  P@10     : {metrics['precision@10']:.3f}")

    # McNemar pairwise tests
    print("\n── McNemar pairwise significance tests ──")
    models = list(all_preds_dict.keys())
    sig_results = []
    for i in range(len(models)):
        for j in range(i+1, len(models)):
            ma, mb = models[i], models[j]
            if len(all_preds_dict[ma]["labels"]) != len(all_preds_dict[mb]["labels"]):
                continue
            p = mcnemar_test(
                all_preds_dict[ma]["preds"],
                all_preds_dict[mb]["preds"],
                all_preds_dict[ma]["labels"]
            )
            sig = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "n.s."
            print(f"  {ma} vs {mb}: p={p:.4f} {sig}")
            sig_results.append({"model_a": ma, "model_b": mb, "p_value": p, "sig": sig})

    pd.DataFrame(sig_results).to_csv(f"{RESULTS_DIR}/mcnemar_tests.csv", index=False)
    return extended

# ── CONTAMINATION CHECK ───────────────────────────────────────────────────────

def contamination_check():
    """
    Simple contamination check: compare model performance on
    'well-known' startups (e.g., Deel, Stripe) vs obscure ones.
    Well-known = top_performer AND name appears in common LLM knowledge.
    """
    print("\n── Contamination check ──")
    # These are famous YC companies that would likely be in LLM training data
    famous = {"Deel", "Stripe", "Airbnb", "Dropbox", "DoorDash", "Instacart",
              "Coinbase", "Brex", "Gusto", "Rippling", "OpenSea", "Zapier"}

    llm_files = {
        "gpt-oss-120b":  "results/gpt-oss-120b_predictions.csv",
        "claude-sonnet": "results/claude-sonnet_predictions.csv",
        "llama3.1-8b":   "results/llama3.1-8b_predictions.csv",
    }

    results = []
    for model, path in llm_files.items():
        if not os.path.exists(path):
            continue
        df = pd.read_csv(path)
        df["famous"] = df["name"].apply(lambda x: x in famous)
        df["correct"] = df["prediction"] == df["true_label"]

        acc_famous  = df[df["famous"]]["correct"].mean() if df["famous"].any() else None
        acc_obscure = df[~df["famous"]]["correct"].mean()
        n_famous    = df["famous"].sum()

        print(f"  {model}: famous acc={acc_famous:.3f} (n={n_famous}), "
              f"obscure acc={acc_obscure:.3f}")
        results.append({"model": model, "acc_famous": acc_famous,
                        "acc_obscure": acc_obscure, "n_famous": n_famous})

    pd.DataFrame(results).to_csv(f"{RESULTS_DIR}/contamination_check.csv", index=False)
    print("  Saved: results/contamination_check.csv")
    print("  Note: Higher acc_famous vs acc_obscure may indicate memorization.")

# ── MAIN ──────────────────────────────────────────────────────────────────────

def main():
    print("=" * 55)
    print("YCBatch — Extended Analysis")
    print("=" * 55)

    # 1. Load data
    if not os.path.exists("ycbatch_dataset.csv"):
        print("ERROR: ycbatch_dataset.csv not found. Run collect_data.py first.")
        return
    df = load_dataset()
    print(f"\nLoaded {len(df)} startups (positive rate: {df['top_performer'].mean():.1%})")

    # 2. ML Baselines
    print("\n── Classical ML Baselines (5-fold CV) ──")
    ml_results = run_ml_baselines(df)

    # 3. Extended LLM metrics
    print("\n── Extended LLM Metrics ──")
    llm_extended = extend_llm_results()

    # 4. Contamination check
    contamination_check()

    # 5. Save combined summary
    ml_rows = [
        {"model": name, **r["metrics"]}
        for name, r in ml_results.items()
    ]
    all_rows = llm_extended + ml_rows
    summary = pd.DataFrame(all_rows)
    out_path = f"{RESULTS_DIR}/extended_summary.csv"
    summary.to_csv(out_path, index=False)

    print(f"\n{'=' * 55}")
    print("── Final Extended Leaderboard ──")
    cols = ["model", "accuracy", "auroc", "ndcg@10",
            "precision@10", "ece", "brier"]
    available = [c for c in cols if c in summary.columns]
    print(summary[available].sort_values("auroc", ascending=False).to_string(index=False))
    print(f"\nSaved: {out_path}")

if __name__ == "__main__":
    main()