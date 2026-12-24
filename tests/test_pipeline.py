import json
import sys

import pytest

import evaluate
import prepare_dataset
from schemas import validate_audit_json


VALID_AUDIT = {
    "jurisdiction": "Delaware, USA",
    "overall_risk": "medium",
    "clauses": [
        {
            "category": "liability_cap",
            "risk_level": "medium",
            "exact_quote": "Liability is capped at fees paid in twelve months.",
            "summary": "The cap limits recovery to a trailing twelve-month fee amount.",
            "recommended_action": "Confirm the cap is proportionate to likely losses.",
        }
    ],
    "missing_protections": [],
    "requires_legal_counsel": False,
}


def test_validate_audit_json_accepts_valid_json():
    audit, error = validate_audit_json(json.dumps(VALID_AUDIT))

    assert error is None
    assert audit is not None
    assert audit.overall_risk.value == "medium"
    assert audit.clauses[0].category.value == "liability_cap"


@pytest.mark.parametrize(
    "raw_output",
    [
        f"```json\n{json.dumps(VALID_AUDIT)}\n```",
        f"Here is the audit:\n{json.dumps(VALID_AUDIT)}",
        json.dumps({key: value for key, value in VALID_AUDIT.items() if key != "requires_legal_counsel"}),
    ],
    ids=["markdown-fence", "preamble", "missing-required-field"],
)
def test_validate_audit_json_rejects_non_schema_output(raw_output):
    audit, error = validate_audit_json(raw_output)

    assert audit is None
    assert error is not None


def test_prepare_dataset_splits_are_deterministic(tmp_path, monkeypatch):
    first_dir = tmp_path / "first"
    second_dir = tmp_path / "second"

    monkeypatch.setattr(
        sys,
        "argv",
        ["prepare_dataset.py", "--mode", "seed", "--output-dir", str(first_dir), "--seed", "73"],
    )
    prepare_dataset.main()
    monkeypatch.setattr(
        sys,
        "argv",
        ["prepare_dataset.py", "--mode", "seed", "--output-dir", str(second_dir), "--seed", "73"],
    )
    prepare_dataset.main()

    output_names = {
        "sft_train.jsonl",
        "sft_val.jsonl",
        "dpo_train.jsonl",
        "dpo_val.jsonl",
        "eval_test.jsonl",
    }
    for output_name in output_names:
        assert (first_dir / output_name).read_bytes() == (second_dir / output_name).read_bytes()


def test_general_instruction_mix_only_augments_sft_train(tmp_path, monkeypatch):
    general_input = tmp_path / "general.jsonl"
    general_messages = [
        {"role": "user", "content": "Write a short greeting."},
        {"role": "assistant", "content": "Hello there."},
    ]
    general_input.write_text(
        json.dumps({"messages": general_messages}) + "\n",
        encoding="utf-8",
    )
    output_dir = tmp_path / "mixed"

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "prepare_dataset.py",
            "--mode",
            "seed",
            "--output-dir",
            str(output_dir),
            "--general-input",
            str(general_input),
            "--general-mix-ratio",
            "0.5",
        ],
    )
    prepare_dataset.main()

    sft_train = [
        json.loads(line)
        for line in (output_dir / "sft_train.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    sft_val = [
        json.loads(line)
        for line in (output_dir / "sft_val.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert len(sft_train) == 2
    assert sum(row["messages"] == general_messages for row in sft_train) == 1
    assert len(sft_val) == 1


def test_score_predictions_reports_f1_schema_rate_and_cost():
    extra_clause = {
        "category": "termination",
        "risk_level": "low",
        "exact_quote": "Either party may terminate on notice.",
        "summary": "Either party has a right to terminate with notice.",
        "recommended_action": "Confirm notice period fits business needs.",
    }
    predicted_audit = dict(VALID_AUDIT)
    predicted_audit["clauses"] = VALID_AUDIT["clauses"] + [extra_clause]
    records = [
        {
            "reference": {
                "overall_risk": "medium",
                "clauses": [
                    {"category": "liability_cap"},
                    {"category": "indemnity"},
                ],
            },
            "raw_output": json.dumps(predicted_audit),
            "prompt_tokens": 100,
            "completion_tokens": 20,
        },
        {
            "reference": {
                "overall_risk": "low",
                "clauses": [{"category": "termination"}],
            },
            "raw_output": "```json\n{}\n```",
            "prompt_tokens": 50,
            "completion_tokens": 10,
        },
    ]

    metrics = evaluate.score_predictions(records)

    assert metrics["json_schema_pass_pct"] == 50.0
    assert metrics["clause_f1"] == 0.4
    assert metrics["avg_prompt_tokens"] == 75.0
    assert metrics["avg_completion_tokens"] == 15.0
    assert evaluate.estimate_cost_per_10k(metrics, 2.0, 10.0) == 3.0
