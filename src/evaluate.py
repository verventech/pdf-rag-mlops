"""
evaluate.py — Automated RAG Evaluation with LLM-as-a-Judge
===========================================================
This is the quality gate in the DVC pipeline.  It:
  1. Loads a "gold set" of (question, ground_truth) pairs.
  2. Queries the local RAG system for each question.
  3. Asks a "Judge" LLM (Llama-3 via Ollama) to score the answer 0.0–1.0.
  4. Logs every score and the average to MLflow.
  5. Exits with code 1 if avg_score < threshold, blocking the CI pipeline.

Why LLM-as-a-Judge?
  Traditional metrics like BLEU or ROUGE measure surface-level token overlap,
  which fails for generative answers where correct paraphrases are common.
  An LLM judge evaluates *semantic correctness*: does the answer convey the
  same meaning as the ground truth, regardless of exact wording?

The judge prompt is deliberately constrained: it must return ONLY a float
between 0.0 and 1.0 so we can parse it deterministically.
"""

import json
import sys
import re
import yaml
import mlflow
import ollama
import requests
import os


def load_params(path: str = "params.yaml") -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def query_rag(question: str, api_base: str) -> str:
    """Send a question to the RAG API and return the answer string."""
    resp = requests.get(f"{api_base}/chat/", params={"question": question}, timeout=120)
    resp.raise_for_status()
    return resp.json()["answer"]


def judge_answer(
    question: str,
    ground_truth: str,
    predicted: str,
    client: ollama.Client,
    model: str,
    temperature: float,
) -> float:
    """
    Ask the Judge LLM to score the predicted answer against the ground truth.

    The prompt forces the model to return a single float in [0.0, 1.0].
    We parse the first float found in the response to handle minor formatting
    variations (e.g. "0.8" vs "Score: 0.8").
    """
    judge_prompt = f"""You are an impartial evaluator.  You will be given:
  - A QUESTION
  - The GROUND TRUTH answer
  - A PREDICTED answer from a RAG system

Score the PREDICTED answer from 0.0 to 1.0 based on factual correctness
and completeness relative to the GROUND TRUTH.

Scoring guide:
  1.0  = Perfect — contains all key facts, no hallucinations.
  0.75 = Good — mostly correct with minor omissions.
  0.5  = Partial — captures some facts but misses important details.
  0.25 = Poor — largely incorrect or irrelevant.
  0.0  = Wrong — completely incorrect or a hallucination.

Respond with ONLY a single number between 0.0 and 1.0.  No explanation.

QUESTION: {question}
GROUND TRUTH: {ground_truth}
PREDICTED: {predicted}

SCORE:"""

    response = client.chat(
        model=model,
        messages=[{"role": "user", "content": judge_prompt}],
        options={"temperature": temperature},
    )

    raw = response["message"]["content"].strip()

    # Parse the first float-like token from the response
    match = re.search(r"(\d+\.?\d*)", raw)
    if match:
        score = float(match.group(1))
        return max(0.0, min(1.0, score))  # clamp to [0, 1]

    print(f"  [judge] Could not parse score from: '{raw}' — defaulting to 0.0")
    return 0.0


def run_evaluation(params: dict) -> float:
    """
    Run the full evaluation loop.  Returns the average judge score.
    """
    eval_cfg = params["evaluate"]
    api_cfg = params["api"]
    mlflow_cfg = params["mlflow"]

    # ── Load Gold Set ────────────────────────────────────────────────────
    with open(eval_cfg["gold_set_path"], "r") as f:
        gold_set = json.load(f)

    print(f"[evaluate] Loaded {len(gold_set)} gold-set entries from {eval_cfg['gold_set_path']}")

    # ── Setup Ollama Judge Client ────────────────────────────────────────
    ollama_host = os.getenv("OLLAMA_HOST", api_cfg["ollama_base_url"])
    judge_client = ollama.Client(host=ollama_host)

    # ── Build the RAG API base URL ───────────────────────────────────────
    api_base = os.getenv(
        "RAG_API_URL",
        f"http://{api_cfg['host']}:{api_cfg['port']}",
    )

    # ── Evaluate Each Pair ───────────────────────────────────────────────
    scores: list[float] = []

    for i, entry in enumerate(gold_set):
        question = entry["question"]
        ground_truth = entry["ground_truth"]

        print(f"\n[{i+1}/{len(gold_set)}] Q: {question}")

        try:
            predicted = query_rag(question, api_base)
        except Exception as e:
            print(f"  [rag] ERROR querying RAG API: {e}")
            predicted = ""

        print(f"  [rag] Predicted: {predicted[:120]}...")

        score = judge_answer(
            question=question,
            ground_truth=ground_truth,
            predicted=predicted,
            client=judge_client,
            model=eval_cfg["judge_model"],
            temperature=eval_cfg["judge_temperature"],
        )
        scores.append(score)
        print(f"  [judge] Score: {score:.2f}")

    avg_score = sum(scores) / len(scores) if scores else 0.0
    print(f"\n[evaluate] Average Judge Score: {avg_score:.4f}  "
          f"(threshold: {eval_cfg['score_threshold']})")

    # ── Log to MLflow ────────────────────────────────────────────────────
    mlflow.set_tracking_uri(mlflow_cfg["tracking_uri"])
    mlflow.set_experiment(mlflow_cfg["experiment_name"])

    with mlflow.start_run(run_name="evaluate"):
        mlflow.log_param("judge_model", eval_cfg["judge_model"])
        mlflow.log_param("gold_set_size", len(gold_set))
        mlflow.log_param("score_threshold", eval_cfg["score_threshold"])
        mlflow.log_metric("avg_judge_score", avg_score)
        for i, s in enumerate(scores):
            mlflow.log_metric(f"score_q{i}", s)

    print("[evaluate] Scores logged to MLflow.")
    return avg_score


# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    params = load_params()
    avg = run_evaluation(params)

    threshold = params["evaluate"]["score_threshold"]
    if avg < threshold:
        print(
            f"\n[evaluate] FAILED — avg score {avg:.4f} < threshold {threshold}. "
            "Blocking deployment.",
            file=sys.stderr,
        )
        sys.exit(1)
    else:
        print(f"\n[evaluate] PASSED — avg score {avg:.4f} >= threshold {threshold}.")
