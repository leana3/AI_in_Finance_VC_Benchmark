"""
YCBatch Benchmark — LLM Evaluation Script
==========================================
Models supported:
  - gemini-2.5-flash    (Google, gratuit)
  - gemini-2.0-flash    (Google, gratuit)
  - llama3.1-8b         (Cerebras, gratuit)
  - mistral-small       (OpenRouter, gratuit)
  - deepseek-r1         (OpenRouter, gratuit)
  - deepseek-v3         (OpenRouter, gratuit)
  - claude-sonnet       (Anthropic, payant)
  - random-baseline     (aucune clé)

Install:
    pip install google-generativeai anthropic cerebras-cloud-sdk openai pandas tqdm scikit-learn

Run examples:
    python run_experiments.py --model mistral-small --limit 10
    python run_experiments.py --model deepseek-r1 --limit 10
    python run_experiments.py --model deepseek-v3 --limit 10
    python run_experiments.py --model gemini-2.5-flash --limit 10
    python run_experiments.py --model llama3.1-8b --limit 10
    python run_experiments.py --model claude-sonnet --limit 10
    python run_experiments.py --model random-baseline
"""

import os, json, time, argparse, random, re
import pandas as pd
import numpy as np
from tqdm import tqdm

# ── PROMPT ────────────────────────────────────────────────────────────────────

SYSTEM_PROMPT = """You are an expert venture capital analyst.
Given a Y Combinator startup profile, predict if this startup is a TOP PERFORMER
in its batch (raised Series A+, went public, or was acquired).

Respond ONLY with a JSON object (no explanation, no markdown, no backticks):
{"prediction": 1, "confidence": 0.75}

prediction = 1 means top performer, 0 means not.
confidence = float between 0.0 and 1.0"""

def build_prompt(row):
    return f"""Startup profile:
Name: {row['name']}
Batch: {row['batch']}
One-liner: {row['description']}
Industry: {row['industry']}
Tags: {row['tags']}
Team size: {row['team_size']}
Country: {row['country']}

Is this a top performer in its YC batch?"""

# ── HELPERS ───────────────────────────────────────────────────────────────────

def parse_json(text):
    text = text.strip()
    match = re.search(r"\{.*?\}", text, re.DOTALL)
    if not match:
        raise ValueError(f"No JSON found in: {text[:100]}")
    return json.loads(match.group())

def call_openrouter(prompt, model_id, retries=5):
    """Generic caller for any OpenRouter model with automatic retry on rate limit."""
    from openai import OpenAI
    client = OpenAI(
        api_key=os.environ["OPENROUTER_API_KEY"],
        base_url="https://openrouter.ai/api/v1",
    )
    for attempt in range(retries):
        try:
            resp = client.chat.completions.create(
                model=model_id,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user",   "content": prompt},
                ],
                temperature=0,
                max_tokens=100,
            )
            text = resp.choices[0].message.content
            return parse_json(text)
        except Exception as e:
            if "429" in str(e) or "rate" in str(e).lower():
                wait = 15 * (attempt + 1)
                print(f"\n  Rate limit, waiting {wait}s before retry ({attempt+1}/{retries})...")
                time.sleep(wait)
            else:
                raise
    raise Exception(f"Failed after {retries} retries")

# ── MODEL CALLERS ─────────────────────────────────────────────────────────────

def call_llama70b(prompt):
    return call_openrouter(prompt, "meta-llama/llama-3.3-70b-instruct:free")

def call_nemotron(prompt):
    # Nemotron needs a stricter prompt to avoid verbose reasoning output
    from openai import OpenAI
    client = OpenAI(
        api_key=os.environ["OPENROUTER_API_KEY"],
        base_url="https://openrouter.ai/api/v1",
    )
    strict_prompt = """Respond with ONLY a JSON object. No thinking. No explanation. No text before or after.
Output format (exactly this):
{"prediction": 0, "confidence": 0.4}

""" + prompt
    for attempt in range(5):
        try:
            resp = client.chat.completions.create(
                model="nvidia/nemotron-3-super-120b-a12b:free",
                messages=[{"role": "user", "content": strict_prompt}],
                temperature=0,
                max_tokens=50,
            )
            text = resp.choices[0].message.content
            return parse_json(text)
        except Exception as e:
            if "429" in str(e) or "rate" in str(e).lower():
                wait = 15 * (attempt + 1)
                print(f"\n  Rate limit, waiting {wait}s ({attempt+1}/5)...")
                time.sleep(wait)
            else:
                raise
    raise Exception("Failed after 5 retries")

def call_qwen3(prompt):
    return call_openrouter(prompt, "qwen/qwen3-coder:free")

def call_gpt_oss(prompt):
    return call_openrouter(prompt, "openai/gpt-oss-120b:free")

def call_gemini(prompt, model_name="gemini-2.5-flash"):
    import google.generativeai as genai
    genai.configure(api_key=os.environ["GOOGLE_API_KEY"])
    m = genai.GenerativeModel(model_name)
    resp = m.generate_content(
        SYSTEM_PROMPT + "\n\n" + prompt,
        generation_config={"temperature": 0})
    return parse_json(resp.text)

def call_gemini_flash(prompt):
    return call_gemini(prompt, model_name="gemini-2.0-flash")

def call_cerebras(prompt):
    from cerebras.cloud.sdk import Cerebras
    client = Cerebras(api_key=os.environ["CEREBRAS_API_KEY"])
    resp = client.chat.completions.create(
        model="llama3.1-8b",
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user",   "content": prompt},
        ],
        temperature=0,
        max_tokens=100,
    )
    return parse_json(resp.choices[0].message.content)

def call_claude(prompt):
    import anthropic
    client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
    resp = client.messages.create(
        model="claude-sonnet-4-20250514",
        max_tokens=100,
        temperature=0,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": prompt}],
    )
    return parse_json(resp.content[0].text)

def call_random(prompt):
    return {
        "prediction": random.randint(0, 1),
        "confidence": random.uniform(0.3, 0.7),
    }

# ── REGISTRY ──────────────────────────────────────────────────────────────────

CALLERS = {
    "llama-3.3-70b":    call_llama70b,
    "nemotron-120b":    call_nemotron,
    "qwen3-coder":      call_qwen3,
    "gpt-oss-120b":     call_gpt_oss,
    "gemini-2.5-flash": call_gemini,
    "gemini-2.0-flash": call_gemini_flash,
    "llama3.1-8b":      call_cerebras,
    "claude-sonnet":    call_claude,
    "random-baseline":  call_random,
}

KEY_MAP = {
    "llama-3.3-70b":    "OPENROUTER_API_KEY",
    "nemotron-120b":    "OPENROUTER_API_KEY",
    "qwen3-coder":      "OPENROUTER_API_KEY",
    "gpt-oss-120b":     "OPENROUTER_API_KEY",
    "gemini-2.5-flash": "GOOGLE_API_KEY",
    "gemini-2.0-flash": "GOOGLE_API_KEY",
    "llama3.1-8b":      "CEREBRAS_API_KEY",
    "claude-sonnet":    "ANTHROPIC_API_KEY",
    "random-baseline":  None,
}

# ── METRICS ───────────────────────────────────────────────────────────────────

def accuracy(labels, preds):
    return sum(l == p for l, p in zip(labels, preds)) / len(labels)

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

# ── MAIN ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model",  required=True, choices=list(CALLERS.keys()))
    parser.add_argument("--input",  default="ycbatch_dataset.csv")
    parser.add_argument("--limit",  type=int, default=None)
    args = parser.parse_args()

    # Check API key
    key_name = KEY_MAP[args.model]
    if key_name and not os.environ.get(key_name):
        print(f"ERROR: {key_name} not set.")
        print(f"Run: $env:{key_name}='your-key-here'")
        exit(1)
    if key_name:
        print(f"✓ {key_name} found.")

    # Load data
    if not os.path.exists(args.input):
        print(f"ERROR: {args.input} not found. Run collect_data.py first.")
        exit(1)

    df = pd.read_csv(args.input)
    if args.limit:
        df = df.sample(args.limit, random_state=42).reset_index(drop=True)
    print(f"✓ Loaded {len(df)} startups\n")

    caller = CALLERS[args.model]
    preds, confs, labels = [], [], []
    errors = 0

    for _, row in tqdm(df.iterrows(), total=len(df), desc=args.model):
        try:
            result = caller(build_prompt(row))
            pred = int(bool(result.get("prediction", 0)))
            conf = float(result.get("confidence", 0.5))
        except Exception as e:
            print(f"\n  Warning: erreur sur '{row['name']}': {e}")
            pred, conf = 0, 0.5
            errors += 1

        preds.append(pred)
        confs.append(conf)
        labels.append(int(row["top_performer"]))
        time.sleep(8)  # 8s = ~7.5 req/min, safe for OpenRouter free (8 req/min limit)

    # Metrics
    acc     = accuracy(labels, preds)
    ece_val = ece(labels, confs)
    ndcg_scores = []
    for _, grp in df.groupby("batch"):
        idx = grp.index.tolist()
        ndcg_scores.append(ndcg_at_k(
            [labels[i] for i in idx],
            [confs[i]  for i in idx]
        ))
    avg_ndcg = float(np.mean(ndcg_scores))

    print(f"\n{'─'*42}")
    print(f"  Model    : {args.model}")
    print(f"  Startups : {len(df)}  (errors: {errors})")
    print(f"  Accuracy : {acc:.3f}")
    print(f"  NDCG@10  : {avg_ndcg:.3f}")
    print(f"  ECE      : {ece_val:.3f}")
    print(f"{'─'*42}")

    # Save predictions
    os.makedirs("results", exist_ok=True)
    out = pd.DataFrame({
        "name":       df["name"].tolist(),
        "batch":      df["batch"].tolist(),
        "true_label": labels,
        "prediction": preds,
        "confidence": confs,
    })
    safe_name = args.model.replace("/", "-")
    out_path = f"results/{safe_name}_predictions.csv"
    out.to_csv(out_path, index=False)
    print(f"✓ Prédictions sauvegardées : {out_path}")

    # Update leaderboard
    summary_path = "results/summary.csv"
    row_summary = {
        "model":    args.model,
        "accuracy": round(acc, 4),
        "ndcg@10":  round(avg_ndcg, 4),
        "ece":      round(ece_val, 4),
        "n":        len(df),
        "errors":   errors,
    }
    if os.path.exists(summary_path):
        summary = pd.read_csv(summary_path)
        summary = summary[summary["model"] != args.model]
        summary = pd.concat([summary, pd.DataFrame([row_summary])], ignore_index=True)
    else:
        summary = pd.DataFrame([row_summary])
    summary.to_csv(summary_path, index=False)
    print(f"✓ Résumé mis à jour : {summary_path}")
    print(f"\n── Leaderboard actuel ──")
    print(summary.sort_values("accuracy", ascending=False).to_string(index=False))

if __name__ == "__main__":
    main()