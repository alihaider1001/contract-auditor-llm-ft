"""Prepare Pydantic-validated SFT and DPO datasets for contract clause auditing.

Supports:
1. Built-in smoke-test seed generator (--mode seed) so the pipeline runs end-to-end immediately.
2. External JSONL ingestion (--mode ingest --input raw_examples.jsonl) for real CUAD / teacher-generated data.

Outputs inside --output-dir:
- sft_train.jsonl
- sft_val.jsonl
- dpo_train.jsonl
- dpo_val.jsonl
- eval_test.jsonl
"""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path
from typing import Dict, List, Tuple

from schemas import ContractAudit, validate_audit_json

SYSTEM_PROMPT = (
    "You are a commercial contract auditing assistant for UK and US SMEs. "
    "Analyze the provided contract excerpt and respond ONLY with a valid JSON object "
    "matching the ContractAudit schema. Do not include markdown fences, greetings, or commentary."
)

# Compact seed examples spanning UK/US jurisdictions to test pipeline end-to-end.
# Replace or augment with CUAD + teacher-generated data for production training.
SEED_EXAMPLES: List[Tuple[str, Dict]] = [
    (
        "This Agreement shall be governed by the laws of England and Wales. Either party may terminate "
        "for convenience upon 14 days written notice. The Supplier's aggregate liability shall not exceed "
        "the total fees paid in the preceding 12 months, except for fraud or death caused by negligence.",
        {
            "jurisdiction": "England & Wales",
            "overall_risk": "low",
            "clauses": [
                {
                    "category": "governing_law",
                    "risk_level": "low",
                    "exact_quote": "This Agreement shall be governed by the laws of England and Wales.",
                    "summary": "Sets standard England and Wales governing law for UK commercial contracts.",
                    "recommended_action": "Accept as drafted if both parties operate in the UK.",
                },
                {
                    "category": "termination",
                    "risk_level": "medium",
                    "exact_quote": "Either party may terminate for convenience upon 14 days written notice.",
                    "summary": "Short 14-day mutual termination-for-convenience window may disrupt active delivery.",
                    "recommended_action": "Negotiate 30 days notice and clarify payment for work in progress.",
                },
                {
                    "category": "liability_cap",
                    "risk_level": "low",
                    "exact_quote": "The Supplier's aggregate liability shall not exceed the total fees paid in the preceding 12 months",
                    "summary": "Standard 12-month fee cap with statutory carve-outs for fraud and negligence.",
                    "recommended_action": "Accept; confirm carve-outs match insurer terms.",
                },
            ],
            "missing_protections": ["data_protection", "confidentiality"],
            "requires_legal_counsel": False,
        },
    ),
    (
        "Customer grants Vendor an irrevocable, worldwide, royalty-free license to use all Customer Data "
        "including outputs to train general AI models. This Agreement automatically renews for successive "
        "12-month terms unless cancelled 90 days prior. Vendor liability is capped at $100.",
        {
            "jurisdiction": None,
            "overall_risk": "critical",
            "clauses": [
                {
                    "category": "ip_ownership",
                    "risk_level": "critical",
                    "exact_quote": "irrevocable, worldwide, royalty-free license to use all Customer Data including outputs to train general AI models",
                    "summary": "Broad perpetual license permits vendor to train public/shared AI models on client data.",
                    "recommended_action": "Strike AI training license entirely; restrict data use strictly to service delivery.",
                },
                {
                    "category": "auto_renewal",
                    "risk_level": "high",
                    "exact_quote": "automatically renews for successive 12-month terms unless cancelled 90 days prior",
                    "summary": "Long 90-day cancellation notice creates lock-in risk for an annual renewal.",
                    "recommended_action": "Reduce notice period to 30 days or require renewal reminder 45 days ahead.",
                },
                {
                    "category": "liability_cap",
                    "risk_level": "critical",
                    "exact_quote": "Vendor liability is capped at $100.",
                    "summary": "Nominal $100 cap shifts virtually all breach and data loss risk onto the customer.",
                    "recommended_action": "Replace with 12 months fees paid plus super-cap for data breaches.",
                },
            ],
            "missing_protections": ["data_protection", "governing_law", "indemnity"],
            "requires_legal_counsel": True,
        },
    ),
    (
        "Governed by the laws of the State of Delaware. All invoices are due net 60 days from receipt. "
        "Client shall indemnify Contractor against all third-party claims arising from Client's breach "
        "of applicable law, excluding Contractor's gross negligence.",
        {
            "jurisdiction": "Delaware, USA",
            "overall_risk": "medium",
            "clauses": [
                {
                    "category": "governing_law",
                    "risk_level": "low",
                    "exact_quote": "Governed by the laws of the State of Delaware.",
                    "summary": "Standard US commercial governing law clause.",
                    "recommended_action": "Accept if US entity counterparty is preferred.",
                },
                {
                    "category": "payment_terms",
                    "risk_level": "medium",
                    "exact_quote": "All invoices are due net 60 days from receipt.",
                    "summary": "Extended 60-day payment cycle can strain SME cash flow.",
                    "recommended_action": "Counter with net 30 days and add late-payment interest terms.",
                },
                {
                    "category": "indemnity",
                    "risk_level": "medium",
                    "exact_quote": "Client shall indemnify Contractor against all third-party claims arising from Client's breach",
                    "summary": "One-way indemnity protects Contractor without reciprocal IP/breach indemnity for Client.",
                    "recommended_action": "Make indemnification mutual and tie it to a defined liability cap.",
                },
            ],
            "missing_protections": ["liability_cap", "termination", "confidentiality"],
            "requires_legal_counsel": True,
        },
    ),
]


def make_rejected_response(valid_json: str, rng: random.Random) -> str:
    """Create realistic bad completions to teach DPO what NOT to do."""
    data = json.loads(valid_json)
    corruption_type = rng.choice(["preamble", "markdown_fence", "missing_field", "hallucinated_risk"])

    if corruption_type == "preamble":
        return f"Sure! Here is the contract audit JSON you requested:\n\n{valid_json}\n\nLet me know if you need edits."
    if corruption_type == "markdown_fence":
        return f"```json\n{valid_json}\n```"
    if corruption_type == "missing_field":
        bad = dict(data)
        bad.pop("requires_legal_counsel", None)
        return json.dumps(bad)
    # hallucinated_risk: drop quotes / flatten risk
    bad = dict(data)
    bad["overall_risk"] = "low" if data["overall_risk"] in {"high", "critical"} else "critical"
    return json.dumps(bad)


def build_chat_record(contract_text: str, audit_json: str) -> Dict:
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Audit this contract excerpt:\n\n{contract_text}"},
            {"role": "assistant", "content": audit_json},
        ],
        "prompt": f"{SYSTEM_PROMPT}\n\nAudit this contract excerpt:\n\n{contract_text}",
        "completion": audit_json,
    }


def write_jsonl(path: Path, rows: List[Dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_general_examples(input_path: Path) -> List[Dict]:
    """Load general SFT chat records without applying the ContractAudit schema."""
    if not input_path.exists():
        raise FileNotFoundError(f"General instruction JSONL not found: {input_path}")

    examples: List[Dict] = []
    with input_path.open("r", encoding="utf-8") as fh:
        for line_number, line in enumerate(fh, start=1):
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if not isinstance(obj, dict):
                raise ValueError(f"General instruction row {line_number} must be a JSON object.")

            messages = obj.get("messages")
            if messages is None and isinstance(obj.get("prompt"), str) and isinstance(
                obj.get("completion"), str
            ):
                messages = [
                    {"role": "user", "content": obj["prompt"]},
                    {"role": "assistant", "content": obj["completion"]},
                ]
            if (
                not isinstance(messages, list)
                or not messages
                or any(
                    not isinstance(message, dict)
                    or not isinstance(message.get("role"), str)
                    or not isinstance(message.get("content"), str)
                    for message in messages
                )
            ):
                raise ValueError(
                    f"General instruction row {line_number} must contain a non-empty "
                    "'messages' list with string role/content fields, or string prompt/completion."
                )
            examples.append({"messages": messages})
    if not examples:
        raise ValueError(f"General instruction JSONL contains no examples: {input_path}")
    return examples


def mix_general_examples(
    sft_train: List[Dict], general_examples: List[Dict], ratio: float, seed: int
) -> List[Dict]:
    """Mix a target fraction of general examples into training, sampling with replacement."""
    if not 0.0 <= ratio < 1.0 or not math.isfinite(ratio):
        raise ValueError("--general-mix-ratio must be finite and in the range [0, 1).")
    if ratio == 0.0:
        return sft_train
    if not general_examples:
        raise ValueError("--general-input must contain examples when --general-mix-ratio is positive.")

    general_count = math.ceil(len(sft_train) * ratio / (1.0 - ratio))
    rng = random.Random(seed)
    mixed = sft_train + rng.choices(general_examples, k=general_count)
    rng.shuffle(mixed)
    return mixed


def load_raw_examples(mode: str, input_path: Path | None, seed: int) -> List[Tuple[str, str]]:
    """Return validated (contract_text, canonical_json) tuples."""
    raw_pairs: List[Tuple[str, str]] = []
    skipped = 0

    if mode == "seed":
        for text, payload in SEED_EXAMPLES:
            raw_pairs.append((text, json.dumps(payload, ensure_ascii=False)))
    else:
        if input_path is None or not input_path.exists():
            raise FileNotFoundError(f"Input JSONL not found: {input_path}")
        with input_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                contract_text = obj["contract_text"]
                response_str = (
                    obj["audit"]
                    if isinstance(obj["audit"], str)
                    else json.dumps(obj["audit"], ensure_ascii=False)
                )
                raw_pairs.append((contract_text, response_str))

    validated: List[Tuple[str, str]] = []
    for text, candidate_json in raw_pairs:
        audit_obj, err = validate_audit_json(candidate_json)
        if err is not None or audit_obj is None:
            skipped += 1
            continue
        canonical = json.dumps(audit_obj.model_dump(mode="json"), ensure_ascii=False)
        validated.append((text.strip(), canonical))

    rng = random.Random(seed)
    rng.shuffle(validated)
    print(f"Validated {len(validated)} examples (skipped {skipped} invalid).")
    return validated


def main() -> None:
    parser = argparse.ArgumentParser(description="Build validated SFT/DPO/Eval JSONL datasets.")
    parser.add_argument("--mode", choices=["seed", "ingest"], default="seed")
    parser.add_argument("--input", type=Path, default=None, help="Raw JSONL with contract_text and audit fields.")
    parser.add_argument("--output-dir", type=Path, default=Path("data"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--general-input",
        type=Path,
        default=None,
        help="JSONL of general chat examples with messages or prompt/completion fields.",
    )
    parser.add_argument(
        "--general-mix-ratio",
        type=float,
        default=0.0,
        help="Target fraction of general examples in sft_train.jsonl (requires --general-input).",
    )
    args = parser.parse_args()

    if not 0.0 <= args.general_mix_ratio < 1.0 or not math.isfinite(args.general_mix_ratio):
        parser.error("--general-mix-ratio must be finite and in the range [0, 1).")
    if args.general_mix_ratio > 0.0 and args.general_input is None:
        parser.error("--general-input is required when --general-mix-ratio is positive.")

    rng = random.Random(args.seed)
    validated = load_raw_examples(args.mode, args.input, args.seed)
    if len(validated) < 3:
        raise RuntimeError("Need at least 3 valid examples to create train/val/test splits.")

    n = len(validated)
    test_cut = max(1, int(n * 0.10))
    val_cut = max(1, int(n * 0.10))
    test_items = validated[:test_cut]
    val_items = validated[test_cut : test_cut + val_cut]
    train_items = validated[test_cut + val_cut :] or validated

    sft_train = [build_chat_record(text, gold) for text, gold in train_items]
    if args.general_mix_ratio > 0.0:
        general_examples = load_general_examples(args.general_input)
        sft_train = mix_general_examples(
            sft_train, general_examples, args.general_mix_ratio, args.seed
        )
    sft_val = [build_chat_record(text, gold) for text, gold in val_items]

    dpo_train = [
        {
            "prompt": f"{SYSTEM_PROMPT}\n\nAudit this contract excerpt:\n\n{text}",
            "chosen": gold,
            "rejected": make_rejected_response(gold, rng),
        }
        for text, gold in train_items
    ]
    dpo_val = [
        {
            "prompt": f"{SYSTEM_PROMPT}\n\nAudit this contract excerpt:\n\n{text}",
            "chosen": gold,
            "rejected": make_rejected_response(gold, rng),
        }
        for text, gold in val_items
    ]

    eval_test = [
        {
            "id": idx,
            "contract_text": text,
            "system_prompt": SYSTEM_PROMPT,
            "reference": json.loads(gold),
        }
        for idx, (text, gold) in enumerate(test_items, start=1)
    ]

    write_jsonl(args.output_dir / "sft_train.jsonl", sft_train)
    write_jsonl(args.output_dir / "sft_val.jsonl", sft_val)
    write_jsonl(args.output_dir / "dpo_train.jsonl", dpo_train)
    write_jsonl(args.output_dir / "dpo_val.jsonl", dpo_val)
    write_jsonl(args.output_dir / "eval_test.jsonl", eval_test)

    print(
        f"Saved splits to {args.output_dir}: "
        f"sft_train={len(sft_train)}, sft_val={len(sft_val)}, "
        f"dpo_train={len(dpo_train)}, eval_test={len(eval_test)}"
    )


if __name__ == "__main__":
    main()
