import io
import json
import zipfile

import convert_cuad_direct
from schemas import validate_audit_json


def _qa_row(title, context, category, quote, answer_start=None):
    return {
        "id": f"{title}-{category}",
        "title": title,
        "context": context,
        "question": f'Highlight parts related to "{category}". Details: test category',
        "answers": {
            "text": [quote],
            "answer_start": [
                context.index(quote) if answer_start is None else answer_start
            ],
        },
    }


def test_maps_lawyer_labels_to_valid_audits_with_verbatim_quotes():
    context = (
        "Supplier's total liability shall not exceed $100. "
        "Agreement automatically renews for successive 12-month terms unless cancelled 90 days prior. "
        "Vendor hereby assigns all right, title, and interest in work product. "
        "Either party may terminate this Agreement on 14 days' written notice. "
        "Neither party will solicit employees of the other for 24 months."
    )
    input_rows = [
        _qa_row("Contract A", context, "Cap On Liability", "Supplier's total liability shall not exceed $100."),
        _qa_row(
            "Contract A",
            context,
            "Renewal Term",
            "Agreement automatically renews for successive 12-month terms unless cancelled 90 days prior.",
        ),
        _qa_row(
            "Contract A",
            context,
            "Ip Ownership Assignment",
            "Vendor hereby assigns all right, title, and interest in work product.",
        ),
        _qa_row(
            "Contract A",
            context,
            "Termination For Convenience",
            "Either party may terminate this Agreement on 14 days' written notice.",
        ),
        _qa_row(
            "Contract A",
            context,
            "No-Solicit of Employees",
            "Neither party will solicit employees of the other for 24 months.",
        ),
    ]
    rows = convert_cuad_direct.convert_records(input_rows)

    assert len(rows) == 1
    clauses = rows[0]["audit"]["clauses"]
    assert [clause["category"] for clause in clauses] == [
        "liability_cap",
        "auto_renewal",
        "ip_ownership",
        "termination",
        "non_solicitation",
    ]
    assert [clause["risk_level"] for clause in clauses] == [
        "critical",
        "high",
        "high",
        "high",
        "high",
    ]
    for clause in clauses:
        assert clause["exact_quote"] in context
    audit, error = validate_audit_json(json.dumps(rows[0]["audit"]))
    assert error is None
    assert audit is not None
    assert convert_cuad_direct.convert_records(input_rows) == rows


def test_reads_native_cuad_json_and_keeps_only_verbatim_omitted_segments():
    context = "The Supplier shall indemnify the Customer against claims."
    payload = {
        "data": [
            {
                "title": "Nested Contract",
                "paragraphs": [
                    {
                        "context": context,
                        "qas": [
                            {
                                "id": "nested-1",
                                "question": 'Review contract related to "Indemnification". Details: indemnity',
                                "answers": [
                                    {
                                        "text": "The Supplier shall indemnify <omitted> the Customer against claims.",
                                        "answer_start": 0,
                                    }
                                ],
                            }
                        ],
                    }
                ],
            }
        ]
    }

    rows = convert_cuad_direct.convert_records(convert_cuad_direct._iter_records(payload))

    assert rows[0]["contract_text"] == context
    assert rows[0]["audit"]["clauses"][0]["category"] == "indemnity"
    assert rows[0]["audit"]["clauses"][0]["exact_quote"] == "The Supplier shall indemnify"
    assert rows[0]["audit"]["clauses"][0]["exact_quote"] in context


def test_uncapped_liability_label_sets_critical_risk_deterministically():
    quote = "The parties shall be liable for damages arising from this Agreement."

    assert (
        convert_cuad_direct.infer_risk_level(
            convert_cuad_direct.ClauseCategory.LIABILITY_CAP,
            quote,
            "uncapped liability",
        )
        == "critical"
    )


def test_normalizes_whitespace_in_contract_and_quote_and_extracts_jurisdiction():
    context = "Governing law: State of Delaware.\n\nSupplier   liability is limited to   fees paid."
    rows = convert_cuad_direct.convert_records(
        [
            _qa_row(
                "Whitespace Contract",
                context,
                "Governing Law",
                "Governing law: State of Delaware.",
            ),
            _qa_row(
                "Whitespace Contract",
                context,
                "Cap On Liability",
                "Supplier liability is limited to fees paid.",
                answer_start=context.index("Supplier"),
            ),
        ]
    )

    assert rows[0]["contract_text"] == (
        "Governing law: State of Delaware. Supplier liability is limited to fees paid."
    )
    clauses = rows[0]["audit"]["clauses"]
    liability_clause = next(clause for clause in clauses if clause["category"] == "liability_cap")
    assert liability_clause["exact_quote"] == "Supplier liability is limited to fees paid."
    assert liability_clause["exact_quote"] in rows[0]["contract_text"]
    assert rows[0]["audit"]["jurisdiction"] == "State of Delaware"


def test_long_contract_chunks_only_include_grounded_clauses():
    governing_quote = "This Agreement is governed by the laws of the State of Illinois."
    liability_quote = "The supplier's total liability shall not exceed fees paid in twelve months."
    context = governing_quote + " " + ("Neutral operational terms apply. " * 18) + liability_quote
    records = [
        _qa_row("Long Contract", context, "Governing Law", governing_quote),
        _qa_row("Long Contract", context, "Cap On Liability", liability_quote),
    ]

    rows = convert_cuad_direct.convert_records(records, max_chars=140, overlap=20)

    assert len(rows) > 1
    assert all(len(row["contract_text"]) <= 140 for row in rows)
    assert all(
        clause["exact_quote"] in row["contract_text"]
        for row in rows
        for clause in row["audit"]["clauses"]
    )
    assert {
        clause["category"]
        for row in rows
        for clause in row["audit"]["clauses"]
    } == {"governing_law", "liability_cap"}
    law_row = next(row for row in rows if row["audit"]["jurisdiction"] is not None)
    assert law_row["audit"]["jurisdiction"] == "State of Illinois"
    assert all(validate_audit_json(json.dumps(row["audit"]))[1] is None for row in rows)


def test_extracts_supported_governing_law_names():
    assert convert_cuad_direct.extract_jurisdiction(
        "This Agreement is governed by the laws of the State of Illinois."
    ) == "State of Illinois"
    assert convert_cuad_direct.extract_jurisdiction(
        "This Agreement shall be governed by the laws of Delaware."
    ) == "Delaware"
    assert convert_cuad_direct.extract_jurisdiction(
        "This Agreement is governed by the laws of England and Wales."
    ) == "England and Wales"


def test_writes_valid_jsonl_rows_to_requested_path(tmp_path):
    context = "The laws of Delaware govern this Agreement."
    rows = convert_cuad_direct.convert_records(
        [_qa_row("Law Contract", context, "Governing Law", context)]
    )
    output = tmp_path / "nested" / "raw_contracts.jsonl"

    convert_cuad_direct.write_jsonl(output, rows)

    saved = json.loads(output.read_text(encoding="utf-8").splitlines()[0])
    assert saved["contract_text"] == context
    assert saved["audit"]["clauses"][0]["category"] == "governing_law"
    assert validate_audit_json(json.dumps(saved["audit"]))[1] is None


def test_reads_official_huggingface_archive_split_without_network(monkeypatch):
    archive_buffer = io.BytesIO()
    with zipfile.ZipFile(archive_buffer, "w") as archive:
        archive.writestr("data/train_separate_questions.json", '{"data": []}')
        archive.writestr("data/test.json", '{"data": [{"title": "test"}]}')

    class FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

        def read(self):
            return archive_buffer.getvalue()

    monkeypatch.setattr(convert_cuad_direct.urllib.request, "urlopen", lambda *_args, **_kwargs: FakeResponse())

    payload = convert_cuad_direct._read_huggingface_json("test", timeout=1)

    assert payload == {"data": [{"title": "test"}]}
