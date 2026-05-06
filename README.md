# YCBatch: Ranking Without Calibration

**A Study of LLM Failure Modes in Imbalanced Decision Tasks**

> Paper submitted to NeurIPS 2026 | [HAL Preprint](#) | [OpenReview](#)

---

## Overview

This repository contains the code, data, and results for **YCBatch**, a benchmark evaluating large language models (LLMs) on startup outperformance prediction within Y Combinator batches.

**Key finding:** LLMs achieve strong ranking (Llama 3.1-8B: NDCG@10 = 0.801, P@10 = 0.7) but are severely miscalibrated (ECE > 0.38), while classical ML achieves near-perfect calibration (ECE = 0.020) but fails at ranking (NDCG@10 <= 0.21). This trade-off persists across SBERT, TinyBERT, and LambdaMART baselines, confirming LLM-scale pretraining as the key factor.

**Proposed pipeline:** LLM ranker → temperature scaling → ML sanity filter

---

## Dataset

2,165 Y Combinator startup profiles (W19-S22) with strict point-in-time features:
- Name, one-liner, description (400 chars), industry, tags, team size, country, batch
- Labels: `top_company` flag OR acquired OR public (IPO)
- Positive rate: 17.7%

Source: [YC-OSS public API](https://github.com/yc-oss/api)

---

## Repository Structure

```
├── ycbatch_dataset.csv          # Full dataset (2,165 startups)
├── results/                     # All experimental results (CSVs)
│   ├── extended_summary.csv     # Full leaderboard
│   ├── fair_comparison.csv      # ML on 500-subset (fair comparison)
│   ├── temperature_scaling.csv  # Calibration experiment
│   ├── hybrid_ranker_results.csv
│   ├── sbert_results.csv
│   ├── bert_results.csv
│   ├── calibration_comparison.csv
│   ├── pairwise_ranking.csv
│   └── *_predictions.csv        # Raw predictions per model
├── figures/                     # All figures (PDF + PNG)
├── run_experiments.py           # LLM inference (all providers)
├── run_baselines.py             # Classical ML baselines
├── run_fair_comparison.py       # ML on same 500-subset as LLMs
├── run_temperature_scaling.py   # Post-hoc calibration
├── run_hybrid_ranker.py         # Rank aggregation hybrid
├── run_sbert_baseline.py        # SBERT + LR baseline
├── run_bert_baseline.py         # TinyBERT fine-tuned baseline
├── run_additional_experiments.py # LambdaMART + calibration methods
├── generate_figures.py        # generate all figures from results
├── scatter_plot.py              # ECE vs NDCG scatter plot
├── requirements.txt
└── README.md
```

---

## Installation

```bash
git clone https://github.com/leana3/AI_in_Finance_VC_Benchmark
cd AI_in_Finance_VC_Benchmark
pip install -r requirements.txt
```

---

## Reproducing Results

### Step 1 - Set API keys

```bash
export ANTHROPIC_API_KEY="sk-ant-..."
export CEREBRAS_API_KEY="csk-..."
export OPENROUTER_API_KEY="sk-or-..."
```

### Step 2 - Run LLM evaluations

```bash
python run_experiments.py
```

Evaluates GPT-OSS-120B, Claude Sonnet, Llama 3.1-8B on 500-startup subset.
Estimated time: ~45-90 min per model. Total API cost: < $5.

### Step 3 - Run ML baselines

```bash
python run_baselines.py       # TF-IDF baselines (full dataset)
python run_fair_comparison.py # ML on same 500-subset as LLMs
python run_sbert_baseline.py  # SBERT + Logistic Regression
python run_bert_baseline.py   # TinyBERT fine-tuned (~6 min CPU)
```

### Step 4 - Run bridging experiments

```bash
python run_temperature_scaling.py   # Temperature scaling
python run_hybrid_ranker.py         # Rank aggregation (alpha* = 1.00)
python run_additional_experiments.py # LambdaMART + calibration methods
```

### Step 5 - Regenerate figures

```bash
python regenerate_figures.py  # All 6 figures from results/
python scatter_plot.py        # ECE vs NDCG scatter (Figure 5)
```

---

## Main Results

| Model | NDCG@10 | P@10 | ECE | Accuracy |
|-------|---------|------|-----|----------|
| **Llama 3.1-8B** | **0.801** | **0.7** | 0.379 | 0.720 |
| Claude Sonnet | 0.727 | 0.6 | 0.607 | 0.672 |
| GPT-OSS-120B | 0.469 | 0.3 | 0.597 | 0.892 |
| Random Forest | 0.208 | 0.2 | **0.020** | **0.916** |
| SBERT + LR | 0.095 | 0.1 | 0.283 | 0.772 |
| TinyBERT (ft.) | 0.142 | 0.2 | 0.384 | 0.764 |
| LambdaMART | 0.069 | 0.1 | 0.275 | 0.732 |

**Temperature scaling:** reduces LLM ECE by 23–33% while NDCG@10 delta = 0.000.  
**Rank aggregation:** optimal alpha* = 1.00 for all LLMs (ML adds no ranking signal).

---

## Prompt Template

```
[SYSTEM] You are an expert VC analyst. Given a YC startup profile,
predict: TOP PERFORMER (Series A+/IPO/acquired)?
Respond ONLY with: {"prediction":1,"confidence":0.75}

[USER] Name:{name}|Batch:{batch}|One-liner:{description}
Industry:{industry}|Tags:{tags}|Team:{team_size}|Country:{country}
Is this a top performer in its YC batch?
```

All models evaluated at temperature = 0, zero-shot.

---

## Citation

```bibtex
@inproceedings{yemenemanfouho2026ycbatch,
  title     = {YCBatch: Ranking Without Calibration -- A Study of LLM Failure Modes in Imbalanced Decision Tasks},
  author    = {Yemene Manfouho, Leana Audrey},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2026}
}
```

---

## License

CC BY 4.0 - see [LICENSE](LICENSE)
