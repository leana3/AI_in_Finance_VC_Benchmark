"""
YCBatch — Hybrid Ranker v2 (Rank Aggregation)
===============================================
Uses RANK AGGREGATION instead of classification:
  1. Normalize LLM scores -> ranks [0,1]
  2. Normalize ML probs   -> ranks [0,1]
  3. Blend: hybrid = alpha*rank_llm + (1-alpha)*rank_ml
  4. Find optimal alpha via NDCG@10 grid search
  5. Apply isotonic calibration on hybrid scores

Run: python run_hybrid_ranker.py
Output: results/hybrid_ranker_results.csv
"""

import os
import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import rankdata
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, brier_score_loss

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

RANDOM_SEED = 42
RESULTS_DIR = "results"
os.makedirs(RESULTS_DIR, exist_ok=True)

# ── METRICS ───────────────────────────────────────────────────────────────────

def ndcg_at_k(labels, scores, k=10):
    pairs = sorted(zip(scores, labels), reverse=True)
    dcg   = sum(l/np.log2(i+2) for i,(_, l) in enumerate(pairs[:k]))
    ideal = sorted(labels, reverse=True)
    idcg  = sum(l/np.log2(i+2) for i,l in enumerate(ideal[:k]))
    return dcg/idcg if idcg > 0 else 0.0

def precision_at_k(labels, scores, k=10):
    ranked = [l for _,l in sorted(zip(scores,labels), reverse=True)]
    return sum(ranked[:k]) / k

def ece_score(labels, confs, n_bins=10):
    labels, confs = np.array(labels), np.array(confs)
    val = 0.0
    for lo, hi in zip(np.linspace(0,1,n_bins+1)[:-1], np.linspace(0,1,n_bins+1)[1:]):
        mask = (confs>=lo)&(confs<hi)
        if mask.sum()==0: continue
        val += mask.sum()*abs(labels[mask].mean()-confs[mask].mean())
    return val/len(labels)

def compute_all(labels, scores):
    preds = (np.array(scores) >= 0.5).astype(int)
    return {
        "accuracy":     float((preds==labels).mean()),
        "auroc":        float(roc_auc_score(labels,scores)) if len(np.unique(labels))>1 else 0.5,
        "brier":        float(brier_score_loss(labels,scores)),
        "ndcg@10":      float(ndcg_at_k(labels.tolist(), list(scores))),
        "precision@10": float(precision_at_k(labels.tolist(), list(scores))),
        "ece":          float(ece_score(labels.tolist(), list(scores))),
    }

def bootstrap_ci(labels, scores, n=1000):
    rng = np.random.RandomState(RANDOM_SEED)
    ndcgs, eces = [], []
    for _ in range(n):
        idx = rng.choice(len(labels), len(labels), replace=True)
        l, s = labels[idx], np.array(scores)[idx]
        if len(np.unique(l))<2: continue
        ndcgs.append(ndcg_at_k(l.tolist(), s.tolist()))
        eces.append(ece_score(l.tolist(), s.tolist()))
    return (f"[{np.percentile(ndcgs,2.5):.3f},{np.percentile(ndcgs,97.5):.3f}]",
            f"[{np.percentile(eces,2.5):.3f},{np.percentile(eces,97.5):.3f}]")

def mcnemar_p(pa, pb, labels):
    ar=(pa==labels); br=(pb==labels)
    b01=((~ar)&br).sum(); b10=(ar&(~br)).sum()
    if b01+b10==0: return 1.0
    chi2=(abs(b01-b10)-1)**2/(b01+b10)
    return float(1-stats.chi2.cdf(chi2,df=1))

def sig(p): return "***" if p<0.001 else "**" if p<0.01 else "*" if p<0.05 else "n.s."

def rank_norm(scores):
    return rankdata(scores)/len(scores)

# ── LOAD DATA ─────────────────────────────────────────────────────────────────

df = pd.read_csv("ycbatch_dataset.csv").sample(500, random_state=RANDOM_SEED).reset_index(drop=True)
df["text"] = (df["name"].fillna("")+" "+df["description"].fillna("")+" "+
              df["industry"].fillna("")+" "+df["tags"].fillna("")+" "+df["country"].fillna(""))
labels = df["top_performer"].values
print(f"Loaded {len(df)} startups ({labels.mean():.1%} positive)")

llm_scores = {}
for m in ["llama3.1-8b","claude-sonnet","gpt-oss-120b"]:
    path = f"{RESULTS_DIR}/{m}_predictions.csv"
    if os.path.exists(path):
        llm_scores[m] = pd.read_csv(path)["confidence"].values
        print(f"  LLM: {m}")

# ── ML OOF SCORES ─────────────────────────────────────────────────────────────

tfidf = TfidfVectorizer(max_features=5000, ngram_range=(1,2))
X = tfidf.fit_transform(df["text"].values)
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
pos=labels.sum(); neg=len(labels)-pos

ml_oof = np.zeros(len(labels))
for tr, te in skf.split(X, labels):
    clf = (XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05,
                         scale_pos_weight=neg/pos, random_state=RANDOM_SEED,
                         eval_metric="logloss", verbosity=0)
           if HAS_XGB else
           LogisticRegression(max_iter=1000, class_weight="balanced", random_state=RANDOM_SEED))
    clf.fit(X[tr], labels[tr])
    ml_oof[te] = clf.predict_proba(X[te])[:,1]

ml_m = compute_all(labels, ml_oof)
print(f"\nML-only: NDCG={ml_m['ndcg@10']:.3f}, P@10={ml_m['precision@10']:.1f}, "
      f"ECE={ml_m['ece']:.3f}, AUROC={ml_m['auroc']:.3f}")

# ── RANK AGGREGATION HYBRID ───────────────────────────────────────────────────

print("\n── Hybrid Ranker (Rank Aggregation + Isotonic Calibration) ──")
results = []

for llm_name, llm_sc in llm_scores.items():
    llm_m = compute_all(labels, llm_sc)
    print(f"\n  LLM: {llm_name}  NDCG={llm_m['ndcg@10']:.3f} ECE={llm_m['ece']:.3f}")

    r_llm = rank_norm(llm_sc)
    r_ml  = rank_norm(ml_oof)

    # Grid search alpha on NDCG@10
    best_a, best_n = 0.0, -1.0
    for a in np.linspace(0.0, 1.0, 41):
        n = ndcg_at_k(labels.tolist(), (a*r_llm+(1-a)*r_ml).tolist())
        if n > best_n: best_n, best_a = n, a

    hybrid_raw = best_a*r_llm + (1-best_a)*r_ml

    # Isotonic calibration (cross-validated)
    hybrid_cal = np.zeros_like(hybrid_raw)
    for tr, te in skf.split(hybrid_raw.reshape(-1,1), labels):
        iso = IsotonicRegression(out_of_bounds="clip")
        iso.fit(hybrid_raw[tr], labels[tr])
        hybrid_cal[te] = iso.predict(hybrid_raw[te])

    m_raw = compute_all(labels, hybrid_raw)
    m_cal = compute_all(labels, hybrid_cal)
    ndcg_ci, ece_ci = bootstrap_ci(labels, hybrid_cal)

    preds_cal = (hybrid_cal >= 0.5).astype(int)
    preds_llm = (llm_sc >= 0.5).astype(int)
    preds_ml  = (ml_oof >= 0.5).astype(int)
    p_llm = mcnemar_p(preds_cal, preds_llm, labels)
    p_ml  = mcnemar_p(preds_cal, preds_ml, labels)

    dndcg = m_cal['ndcg@10'] - llm_m['ndcg@10']
    dece  = llm_m['ece'] - m_cal['ece']

    print(f"    Best alpha={best_a:.2f}  (1.0=pure LLM, 0.0=pure ML)")
    print(f"    Raw hybrid:     NDCG={m_raw['ndcg@10']:.3f}, ECE={m_raw['ece']:.3f}")
    print(f"    +Isotonic cal:  NDCG={m_cal['ndcg@10']:.3f} {ndcg_ci}, "
          f"ECE={m_cal['ece']:.3f} {ece_ci}, P@10={m_cal['precision@10']:.1f}")
    print(f"    vs LLM-only: ΔNDCG={dndcg:+.3f}, ΔECE={dece:+.3f}  "
          f"p={p_llm:.4f}{sig(p_llm)}")
    print(f"    vs ML-only:  p={p_ml:.4f}{sig(p_ml)}")

    results.append({
        "model": f"Hybrid ({llm_name})",
        "best_alpha": best_a, **m_cal,
        "ndcg_ci": ndcg_ci, "ece_ci": ece_ci,
        "ndcg_gain_vs_llm": round(dndcg,3),
        "ece_gain_vs_llm":  round(dece,3),
        "p_vs_llm": round(p_llm,4), "sig_vs_llm": sig(p_llm),
        "p_vs_ml":  round(p_ml,4),  "sig_vs_ml":  sig(p_ml),
    })

# ── SUMMARY ───────────────────────────────────────────────────────────────────

print("\n"+"="*72)
print("── FINAL LEADERBOARD ──")
print(f"{'Model':<38} {'NDCG':>6} {'P@10':>5} {'ECE':>6} {'AUROC':>6} Notes")
print("-"*72)
best_llm = max(llm_scores, key=lambda m: ndcg_at_k(labels.tolist(),
                                                     llm_scores[m].tolist()))
lm = compute_all(labels, llm_scores[best_llm])
print(f"{'ML-only':<38} {ml_m['ndcg@10']:>6.3f} {ml_m['precision@10']:>5.1f} "
      f"{ml_m['ece']:>6.3f} {ml_m['auroc']:>6.3f}")
print(f"{'LLM-only ('+best_llm+')':<38} {lm['ndcg@10']:>6.3f} {lm['precision@10']:>5.1f} "
      f"{lm['ece']:>6.3f} {lm['auroc']:>6.3f}")
for r in results:
    note = f"α={r['best_alpha']:.2f} ΔNDCG={r['ndcg_gain_vs_llm']:+.3f}"
    print(f"{r['model']:<38} {r['ndcg@10']:>6.3f} {r['precision@10']:>5.1f} "
          f"{r['ece']:>6.3f} {r['auroc']:>6.3f}  {note}")

rows = [{"model":"ML-only",**ml_m},
        {"model":f"LLM-only({best_llm})",**lm},
        *[{k:v for k,v in r.items()} for r in results]]
pd.DataFrame(rows).to_csv(f"{RESULTS_DIR}/hybrid_ranker_results.csv", index=False)
print(f"\n✓ Saved: {RESULTS_DIR}/hybrid_ranker_results.csv")