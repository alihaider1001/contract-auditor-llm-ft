"""Automated evaluation harness comparing Base, SFT, SFT+DPO, or API models.

Calls any OpenAI-compatible chat completions endpoint (vLLM, Ollama, OpenAI,
OpenRouter, Groq, etc.) and scores outputs on the held-out eval_test.jsonl split:
- JSON Schema Pass Rate (%)
- Clause Extraction F1 (micro)
- Overall Risk Accuracy (%)
- p95 Inference Latency (ms)
- Estimated Cost per 10,000 Calls ($)
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path
from typing import Dict, List, Set, Tuple
from urllib import request

from schemas import validate_audit_json


def call_openai_compatible(
    base_url: str,
    api_key: str,
    model: str,
    system_prompt: str,
    contract_text: str,
    timeout: int = 120,
) -> Tuple[str, float, int, int]:
    """Return (content, latency_ms, prompt_tokens, completion_tokens)."""
    url = base_url.rstrip("/") + "/chat/completions"
    payload = {
        "model": model,
        "temperature": 0.0,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"Audit this contract excerpt:\n\n{contract_text}"},
        ],
    }
    body = json.dumps(payload).encode("utf-8")
    req = request.Request(
        url,
        data=body,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    start = time.perf_counter()
    with request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    latency_ms = (time.perf_counter() - start) * 1000.0
    content = data["choices"][0]["message"]["content"]
    usage = data.get("usage") or {}
    return (
        content,
        latency_ms,
        int(usage.get("prompt_tokens", 0)),
        int(usage.get("completion_tokens", 0)),
    )


def percentile(values: List[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, math.ceil((pct / 100.0) * len(ordered)) - 1))
    return ordered[idx]


def compute_clause_f1(pred_cats: Set[str], gold_cats: Set[str]) -> Tuple[int, int, int]:
    tp = len(pred_cats & gold_cats)
    fp = len(pred_cats - gold_cats)
    fn = len(gold_cats - pred_cats)
    return tp, fp, fn


def score_predictions(records: List[Dict]) -> Dict:
    """Compute aggregate metrics from list of {'reference': ..., 'raw_output': ..., 'latency_ms': ..., ...}."""
    total = len(records)
    valid_count = 0
    risk_correct = 0
    total_tp = total_fp = total_fn = 0
    latencies: List[float] = []
    prompt_toks = 0
    completion_toks = 0

    for item in records:
        ref = item["reference"]
        raw = item["raw_output"]
        latencies.append(float(item.get("latency_ms", 0.0)))
        prompt_toks += int(item.get("prompt_tokens", 0))
        completion_toks += int(item.get("completion_tokens", 0))

        gold_cats = {c["category"] for c in ref.get("clauses", [])}
        audit_obj, err = validate_audit_json(raw)
        if err is None and audit_obj is not None:
            valid_count += 1
            if audit_obj.overall_risk.value == ref.get("overall_risk"):
                risk_correct += 1
            pred_cats = {c.category.value for c in audit_obj.clauses}
            tp, fp, fn = compute_clause_f1(pred_cats, gold_cats)
        else:
            tp, fp, fn = 0, 0, len(gold_cats)
        total_tp += tp
        total_fp += fp
        total_fn += fn

    denom = (2 * total_tp) + total_fp + total_fn
    f1 = (2 * total_tp / denom) if denom else 0.0
    return {
        "n_samples": total,
        "json_schema_pass_pct": round((valid_count / total) * 100.0, 2) if total else 0.0,
        "clause_f1": round(f1, 4),
        "risk_accuracy_pct": round((risk_correct / total) * 100.0, 2) if total else 0.0,
        "p95_latency_ms": round(percentile(latencies, 95), 1),
        "avg_prompt_tokens": round(prompt_toks / total, 1) if total else 0.0,
        "avg_completion_tokens": round(completion_toks / total, 1) if total else 0.0,
    }


def estimate_cost_per_10k(
    metrics: Dict, input_cost_per_1m: float, output_cost_per_1m: float
) -> float:
    cost_per_call = (
        (metrics["avg_prompt_tokens"] / 1_000_000.0) * input_cost_per_1m
        + (metrics["avg_completion_tokens"] / 1_000_000.0) * output_cost_per_1m
    )
    return round(cost_per_call * 10_000, 2)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a contract auditing model on eval_test.jsonl.")
    parser.add_argument("--eval-file", type=Path, default=Path("data/eval_test.jsonl"))
    parser.add_argument("--label", type=str, required=True, help="Display label, e.g. 'Qwen2.5-7B SFT+DPO'.")
    parser.add_argument("--base-url", type=str, required=True, help="OpenAI-compatible API base URL.")
    parser.add_argument("--model", type=str, required=True, help="Model name served at base-url.")
    parser.add_argument("--api-key-env", type=str, default="OPENAI_API_KEY")
    parser.add_argument("--input-cost-per-1m", type=float, default=0.0)
    parser.add_argument("--output-cost-per-1m", type=float, default=0.0)
    parser.add_argument("--output-json", type=Path, default=None)
    args = parser.parse_args()

    api_key = os.getenv(args.api_key_env, "local-dev-key")
    rows = [json.loads(line) for line in args.eval_file.read_text(encoding="utf-8").splitlines() if line.strip()]

    results: List[Dict] = []
    for row in rows:
        raw, latency_ms, p_tok, c_tok = call_openai_compatible(
            base_url=args.base_url,
            api_key=api_key,
            model=args.model,
            system_prompt=row["system_prompt"],
            contract_text=row["contract_text"],
        )
        results.append(
            {
                "id": row["id"],
                "reference": row["reference"],
                "raw_output": raw,
                "latency_ms": latency_ms,
                "prompt_tokens": p_tok,
                "completion_tokens": c_tok,
            }
        )

    metrics = score_predictions(results)
    metrics["label"] = args.label
    metrics["est_cost_per_10k_usd"] = estimate_cost_per_10k(
        metrics, args.input_cost_per_1m, args.output_cost_per_1m
    )

    print(
        f"| {metrics['label']} | {metrics['json_schema_pass_pct']}% | "
        f"{metrics['clause_f1']} | {metrics['risk_accuracy_pct']}% | "
        f"{metrics['p95_latency_ms']} ms | ${metrics['est_cost_per_10k_usd']} |"
    )

    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps({"metrics": metrics, "predictions": results}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
