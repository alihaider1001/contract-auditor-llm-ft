import json

import pytest

import build_from_cuad


VALID_AUDIT = {
    "jurisdiction": None,
    "overall_risk": "low",
    "clauses": [],
    "missing_protections": [],
    "requires_legal_counsel": False,
}


def _reply(excerpts, audits=None):
    audits = audits or {excerpt["id"]: VALID_AUDIT for excerpt in excerpts}
    return json.dumps(
        {
            "items": [
                {"id": excerpt["id"], "audit": audits[excerpt["id"]]}
                for excerpt in excerpts
            ]
        }
    )


def test_loads_cuad_context_and_splits_long_excerpts(tmp_path):
    source = tmp_path / "cuad.json"
    source.write_text(
        json.dumps(
            {
                "data": [
                    {
                        "title": "Contract A",
                        "paragraphs": [{"context": "First clause. Second clause."}],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    excerpts = build_from_cuad.load_excerpts(str(source), timeout=1, max_chars=16)

    assert [row["id"] for row in excerpts] == ["Contract A:0:0", "Contract A:0:1"]
    assert all(len(row["contract_text"]) <= 16 for row in excerpts)
    assert "First clause." in excerpts[0]["contract_text"]
    assert "Second clause." in excerpts[1]["contract_text"]


def test_drops_invalid_audits_and_records_them_as_completed(tmp_path, monkeypatch):
    excerpts = [
        {"id": "valid:0", "contract_text": "valid excerpt"},
        {"id": "invalid:0", "contract_text": "invalid excerpt"},
    ]
    monkeypatch.setattr(
        build_from_cuad,
        "call_teacher",
        lambda _url, _key, _model, batch, _timeout: _reply(
            batch,
            {
                "valid:0": VALID_AUDIT,
                "invalid:0": "```json\n{}\n```",
            },
        ),
    )
    output = tmp_path / "raw_contracts.jsonl"

    valid, invalid, skipped = build_from_cuad.build(
        excerpts, output, "http://teacher/v1", "key", "model", 1, 2, False
    )

    rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
    progress = [
        json.loads(line)
        for line in output.with_suffix(".jsonl.progress.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    assert (valid, invalid, skipped) == (1, 1, 0)
    assert [row["id"] for row in rows] == ["valid:0"]
    assert [item["status"] for item in progress] == ["valid", "invalid"]


def test_resume_keeps_completed_batches_after_teacher_failure(tmp_path, monkeypatch):
    excerpts = [
        {"id": "first:0", "contract_text": "first excerpt"},
        {"id": "second:0", "contract_text": "second excerpt"},
    ]
    calls = []

    def fail_on_second_batch(_url, _key, _model, batch, _timeout):
        calls.append([row["id"] for row in batch])
        if batch[0]["id"] == "second:0" and len(calls) == 2:
            raise OSError("teacher unavailable")
        return _reply(batch)

    monkeypatch.setattr(build_from_cuad, "call_teacher", fail_on_second_batch)
    output = tmp_path / "raw_contracts.jsonl"
    args = (excerpts, output, "http://teacher/v1", "key", "model", 1, 1)

    with pytest.raises(RuntimeError, match="Rerun with --resume"):
        build_from_cuad.build(*args, resume=False)

    valid, invalid, skipped = build_from_cuad.build(*args, resume=True)

    rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
    assert (valid, invalid, skipped) == (1, 0, 1)
    assert [row["id"] for row in rows] == ["first:0", "second:0"]
    assert calls == [["first:0"], ["second:0"], ["second:0"]]
