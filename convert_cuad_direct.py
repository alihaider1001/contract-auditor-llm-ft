"""Convert lawyer-labeled CUAD spans into schema-validated audit JSONL."""

from __future__ import annotations

import argparse
import io
import json
import re
import urllib.request
import zipfile
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

from schemas import ClauseCategory, validate_audit_json

CUAD_ARCHIVE_URL = "https://github.com/TheAtticusProject/cuad/raw/main/data.zip"

CATEGORY_MAP = {
    "cap on liability": ClauseCategory.LIABILITY_CAP,
    "uncapped liability": ClauseCategory.LIABILITY_CAP,
    "governing law": ClauseCategory.GOVERNING_LAW,
    "termination for convenience": ClauseCategory.TERMINATION,
    "termination": ClauseCategory.TERMINATION,
    "renewal term": ClauseCategory.AUTO_RENEWAL,
    "notice period to terminate renewal": ClauseCategory.AUTO_RENEWAL,
    "ip ownership assignment": ClauseCategory.IP_OWNERSHIP,
    "joint ip ownership": ClauseCategory.IP_OWNERSHIP,
    "non-solicit": ClauseCategory.NON_SOLICITATION,
    "no-solicit of customers": ClauseCategory.NON_SOLICITATION,
    "no-solicit of employees": ClauseCategory.NON_SOLICITATION,
    "non-solicit of employees": ClauseCategory.NON_SOLICITATION,
    "no solicitation of customers": ClauseCategory.NON_SOLICITATION,
    "no solicitation of employees": ClauseCategory.NON_SOLICITATION,
    "indemnification": ClauseCategory.INDEMNITY,
    "indemnity": ClauseCategory.INDEMNITY,
    "confidentiality": ClauseCategory.CONFIDENTIALITY,
    "data protection": ClauseCategory.DATA_PROTECTION,
    "personally identifiable information": ClauseCategory.DATA_PROTECTION,
    "payment terms": ClauseCategory.PAYMENT_TERMS,
}

CATEGORY_NAMES = {
    ClauseCategory.LIABILITY_CAP: "liability cap",
    ClauseCategory.GOVERNING_LAW: "governing law",
    ClauseCategory.TERMINATION: "termination for convenience",
    ClauseCategory.AUTO_RENEWAL: "renewal term",
    ClauseCategory.IP_OWNERSHIP: "intellectual property ownership",
    ClauseCategory.NON_SOLICITATION: "non-solicitation",
    ClauseCategory.INDEMNITY: "indemnity",
    ClauseCategory.CONFIDENTIALITY: "confidentiality",
    ClauseCategory.DATA_PROTECTION: "data protection",
    ClauseCategory.PAYMENT_TERMS: "payment terms",
}

CATEGORY_ACTIONS = {
    ClauseCategory.LIABILITY_CAP: "Check the cap amount, scope, and carve-outs against the intended risk allocation.",
    ClauseCategory.GOVERNING_LAW: "Confirm the governing law and forum are acceptable to the parties.",
    ClauseCategory.TERMINATION: "Confirm termination rights and notice periods are appropriately mutual.",
    ClauseCategory.AUTO_RENEWAL: "Review renewal length, notice deadline, and cancellation mechanics.",
    ClauseCategory.IP_OWNERSHIP: "Confirm ownership, assignment scope, and any retained rights.",
    ClauseCategory.NON_SOLICITATION: "Review restricted parties, duration, and permitted solicitation exceptions.",
    ClauseCategory.INDEMNITY: "Review covered claims, defense control, and whether the obligation is mutual.",
    ClauseCategory.CONFIDENTIALITY: "Confirm protected information, exclusions, duration, and permitted disclosures.",
    ClauseCategory.DATA_PROTECTION: "Review data use, security duties, and applicable privacy obligations.",
    ClauseCategory.PAYMENT_TERMS: "Confirm payment deadlines, late charges, and disputed-invoice procedures.",
}


def _read_local_json(path: Path) -> object:
    text = path.read_text(encoding="utf-8")
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        rows = []
        for line_number, line in enumerate(text.splitlines(), start=1):
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSON on line {line_number}: {exc}") from exc
        if not rows:
            raise ValueError(f"No CUAD records found in {path}.")
        return rows


def _read_huggingface_json(split: str, timeout: int) -> object:
    try:
        with urllib.request.urlopen(CUAD_ARCHIVE_URL, timeout=timeout) as response:
            archive_data = response.read()
    except OSError as exc:
        raise RuntimeError(f"Could not download the official CUAD archive: {exc}") from exc

    expected_name = "train_separate_questions.json" if split == "train" else "test.json"
    with zipfile.ZipFile(io.BytesIO(archive_data)) as archive:
        matching_names = [name for name in archive.namelist() if name.endswith(expected_name)]
        if len(matching_names) != 1:
            raise ValueError(f"Expected one {expected_name} in the CUAD archive, found {len(matching_names)}.")
        with archive.open(matching_names[0]) as source_file:
            return json.load(source_file)


def _iter_records(payload: object) -> Iterable[Dict]:
    if isinstance(payload, dict) and isinstance(payload.get("data"), list):
        data = payload["data"]
        if data and isinstance(data[0], dict) and isinstance(data[0].get("paragraphs"), list):
            for contract in data:
                if not isinstance(contract, dict):
                    raise ValueError("CUAD data entries must be objects.")
                title = str(contract.get("title") or contract.get("id") or "")
                for paragraph in contract.get("paragraphs", []):
                    if not isinstance(paragraph, dict):
                        raise ValueError(f"Paragraph in {title!r} must be an object.")
                    context = paragraph.get("context")
                    if not isinstance(context, str):
                        raise ValueError(f"Paragraph in {title!r} has no string context.")
                    for question in paragraph.get("qas", []):
                        if not isinstance(question, dict):
                            raise ValueError(f"Question in {title!r} must be an object.")
                        yield {
                            "id": question.get("id", ""),
                            "title": title,
                            "context": context,
                            "question": question.get("question"),
                            "answers": question.get("answers", []),
                        }
            return
        payload = data

    if isinstance(payload, dict):
        payload = [payload]
    if not isinstance(payload, list):
        raise ValueError("CUAD input must be a JSON object or list of records.")
    for row_index, row in enumerate(payload):
        if not isinstance(row, dict):
            raise ValueError(f"CUAD row {row_index} must be an object.")
        if not isinstance(row.get("context"), str) or not isinstance(row.get("question"), str):
            raise ValueError(f"CUAD row {row_index} must contain string context and question.")
        yield row


def _label_from_question(question: str) -> Optional[str]:
    match = re.search(r'related to\s+["“](.+?)["”]', question, flags=re.IGNORECASE)
    if match:
        return match.group(1).strip().casefold()

    details = re.search(r"details:\s*(.+?)\s*$", question, flags=re.IGNORECASE)
    if details:
        return details.group(1).strip().casefold()
    return None


def _answer_entries(answers: object) -> Iterable[Tuple[str, Optional[int]]]:
    if isinstance(answers, dict):
        texts = answers.get("text", [])
        starts = answers.get("answer_start", [])
        if isinstance(texts, str):
            texts = [texts]
        if isinstance(starts, int):
            starts = [starts]
        if not isinstance(texts, list):
            return
        for index, text in enumerate(texts):
            start = starts[index] if isinstance(starts, list) and index < len(starts) else None
            yield text, start if isinstance(start, int) else None
    elif isinstance(answers, list):
        for answer in answers:
            if isinstance(answer, dict) and isinstance(answer.get("text"), str):
                start = answer.get("answer_start")
                yield answer["text"], start if isinstance(start, int) else None


def normalize_whitespace(text: str) -> str:
    return " ".join(text.split())


def _verbatim_quotes(context: str, answer_text: str, answer_start: Optional[int]) -> List[str]:
    normalized_context = normalize_whitespace(context)
    normalized_answer = normalize_whitespace(answer_text)
    if not normalized_answer or normalized_answer.casefold() in {"yes", "no"}:
        return []

    candidates = [normalized_answer]
    candidates.extend(
        normalize_whitespace(part)
        for part in re.split(r"<omitted>", normalized_answer, flags=re.IGNORECASE)
    )
    quotes: List[str] = []
    for candidate in candidates:
        if len(candidate) < 5:
            continue
        position = -1
        if candidate == normalized_answer and answer_start is not None:
            if 0 <= answer_start <= len(context):
                position = len(normalize_whitespace(context[:answer_start]))
                if normalized_context[position : position + len(candidate)] != candidate:
                    position = -1
        if position < 0:
            position = normalized_context.find(candidate)
        if position >= 0:
            quote = normalized_context[position : position + len(candidate)]
            if quote not in quotes:
                quotes.append(quote)
    if not quotes:
        raise ValueError(f"CUAD answer is not a verbatim span of its context: {answer_text!r}")
    return quotes


def _duration_days(text: str) -> List[int]:
    units = {"day": 1, "days": 1, "month": 30, "months": 30, "year": 365, "years": 365}
    durations = []
    for amount, unit in re.findall(r"\b(\d+)\s*(days?|months?|years?)\b", text.casefold()):
        durations.append(int(amount) * units[unit])
    return durations


def split_contract(text: str, max_chars: int = 3500, overlap: int = 300) -> List[str]:
    normalized = normalize_whitespace(text)
    if max_chars <= 0 or overlap < 0 or overlap >= max_chars:
        raise ValueError("max_chars must be positive and overlap must be in [0, max_chars).")
    if not normalized:
        return []

    chunks: List[str] = []
    start = 0
    while start < len(normalized):
        hard_end = min(start + max_chars, len(normalized))
        end = hard_end
        if hard_end < len(normalized):
            minimum_boundary = start + max_chars // 2
            sentence_boundaries = [
                normalized.rfind(marker, start, hard_end)
                for marker in (". ", "? ", "! ", "; ")
            ]
            sentence_boundary = max(sentence_boundaries)
            if sentence_boundary >= minimum_boundary:
                end = sentence_boundary + 1
            else:
                word_boundary = normalized.rfind(" ", start, hard_end)
                if word_boundary > start:
                    end = word_boundary

        chunk = normalized[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(normalized):
            break
        effective_overlap = min(overlap, end - start - 1)
        start = max(start + 1, end - effective_overlap)
        while start < len(normalized) and normalized[start].isspace():
            start += 1
    return chunks


_US_STATES = (
    "Alabama", "Alaska", "Arizona", "Arkansas", "California", "Colorado", "Connecticut",
    "Delaware", "Florida", "Georgia", "Hawaii", "Idaho", "Illinois", "Indiana", "Iowa",
    "Kansas", "Kentucky", "Louisiana", "Maine", "Maryland", "Massachusetts", "Michigan",
    "Minnesota", "Mississippi", "Missouri", "Montana", "Nebraska", "Nevada", "New Hampshire",
    "New Jersey", "New Mexico", "New York", "North Carolina", "North Dakota", "Ohio",
    "Oklahoma", "Oregon", "Pennsylvania", "Rhode Island", "South Carolina", "South Dakota",
    "Tennessee", "Texas", "Utah", "Vermont", "Virginia", "Washington", "West Virginia",
    "Wisconsin", "Wyoming",
)


def extract_jurisdiction(governing_law_quote: str) -> Optional[str]:
    quote = normalize_whitespace(governing_law_quote)
    if re.search(r"\bEngland\s+(?:and|&)\s+Wales\b", quote, flags=re.IGNORECASE):
        return "England and Wales"
    if re.search(r"\bScotland\b", quote, flags=re.IGNORECASE):
        return "Scotland"
    if re.search(r"\bNorthern Ireland\b", quote, flags=re.IGNORECASE):
        return "Northern Ireland"

    for state in _US_STATES:
        if re.search(rf"\bState\s+of\s+{re.escape(state)}\b", quote, flags=re.IGNORECASE):
            return f"State of {state}"
        if re.search(
            rf"\b(?:laws?\s+of|governed\s+by(?:\s+the)?(?:\s+laws?\s+of)?)"
            rf"\s+(?:the\s+)?{re.escape(state)}\b",
            quote,
            flags=re.IGNORECASE,
        ):
            return state
    return None


def infer_risk_level(
    category: ClauseCategory,
    exact_quote: str,
    source_label: Optional[str] = None,
) -> str:
    text = exact_quote.casefold()
    durations = _duration_days(text)

    if category == ClauseCategory.GOVERNING_LAW:
        return "low"
    if category == ClauseCategory.LIABILITY_CAP:
        if source_label == "uncapped liability" or re.search(
            r"\b(uncapped|unlimited|without limitation)\b", text
        ):
            return "critical"
        money = re.search(r"[$£€]\s*([\d,]+)", text)
        if money and int(money.group(1).replace(",", "")) < 1000:
            return "critical"
        return "medium"
    if category == ClauseCategory.TERMINATION:
        if any(0 < duration < 30 for duration in durations):
            return "high"
        if "either party" in text or "each party" in text:
            return "low"
        return "medium"
    if category == ClauseCategory.AUTO_RENEWAL:
        if any(term in text for term in ("notice", "prior")) and any(
            duration >= 60 for duration in durations
        ):
            return "high"
        return "medium"
    if category == ClauseCategory.IP_OWNERSHIP:
        if any(term in text for term in ("irrevocable", "perpetual", "worldwide")):
            return "critical"
        return "high"
    if category == ClauseCategory.NON_SOLICITATION:
        if any(duration > 730 for duration in durations):
            return "critical"
        if any(duration >= 365 for duration in durations):
            return "high"
        return "medium"
    if category == ClauseCategory.INDEMNITY:
        if any(term in text for term in ("only the customer", "only customer", "only the supplier", "one-way")):
            return "high"
        return "medium"
    if category == ClauseCategory.DATA_PROTECTION:
        if any(term in text for term in ("train ai", "train general", "sell personal data", "unrestricted use")):
            return "critical"
        return "high"
    if category == ClauseCategory.PAYMENT_TERMS:
        if any(duration >= 90 for duration in durations):
            return "high"
        if any(duration >= 60 for duration in durations):
            return "medium"
        return "low"
    if category == ClauseCategory.CONFIDENTIALITY:
        return "high" if "no obligation" in text or "without restriction" in text else "medium"
    return "medium"


def convert_records(
    records: Iterable[Dict],
    max_chars: int = 3500,
    overlap: int = 300,
) -> List[Dict]:
    grouped: Dict[Tuple[str, str], Dict] = {}
    for record_index, row in enumerate(records):
        title = str(row.get("title") or row.get("id") or f"contract-{record_index}")
        raw_context = row["context"]
        if not isinstance(raw_context, str) or not raw_context.strip():
            raise ValueError(f"CUAD record {record_index} has no non-empty contract context.")
        context = normalize_whitespace(raw_context)
        question = row.get("question")
        if not isinstance(question, str):
            raise ValueError(f"CUAD record {record_index} has no string question.")
        key = (title, context)
        contract = grouped.setdefault(
            key,
            {
                "id": title,
                "contract_text": context,
                "clauses_by_category": {},
                "labels_by_category": {},
            },
        )

        label = _label_from_question(question)
        category = CATEGORY_MAP.get(label) if label else None
        if category is None or category in contract["clauses_by_category"]:
            continue
        for answer_text, answer_start in _answer_entries(row.get("answers", [])):
            if not isinstance(answer_text, str):
                continue
            quotes = _verbatim_quotes(raw_context, answer_text, answer_start)
            if quotes:
                contract["clauses_by_category"][category] = quotes[0]
                contract["labels_by_category"][category] = label
                break

    rows = []
    used_ids = set()
    for (_, _), contract in grouped.items():
        contract_clauses = []
        for category, quote in contract["clauses_by_category"].items():
            risk = infer_risk_level(
                category, quote, contract["labels_by_category"].get(category)
            )
            contract_clauses.append(
                {
                    "category": category.value,
                    "risk_level": risk,
                    "exact_quote": quote,
                    "summary": (
                        f"CUAD identifies a {CATEGORY_NAMES[category]} clause; "
                        f"the source text triggers a rule-based {risk} risk rating."
                    ),
                    "recommended_action": CATEGORY_ACTIONS[category],
                }
            )

        risk_order = {"low": 0, "medium": 1, "high": 2, "critical": 3}
        chunks = split_contract(contract["contract_text"], max_chars, overlap)
        for chunk_index, chunk in enumerate(chunks):
            chunk_clauses = [
                clause for clause in contract_clauses if clause["exact_quote"] in chunk
            ]
            overall_risk = max(
                (clause["risk_level"] for clause in chunk_clauses),
                key=lambda risk: risk_order[risk],
                default="low",
            )
            governing_law = next(
                (
                    clause["exact_quote"]
                    for clause in chunk_clauses
                    if clause["category"] == ClauseCategory.GOVERNING_LAW.value
                ),
                None,
            )
            audit = {
                "jurisdiction": extract_jurisdiction(governing_law) if governing_law else None,
                "overall_risk": overall_risk,
                "clauses": chunk_clauses,
                "missing_protections": [],
                "requires_legal_counsel": overall_risk in {"high", "critical"},
            }

            raw_audit = json.dumps(audit, ensure_ascii=False)
            audit_obj, error = validate_audit_json(raw_audit)
            if error is not None or audit_obj is None:
                raise ValueError(
                    f"Generated audit for {contract['id']!r} chunk {chunk_index} "
                    f"failed schema validation: {error}"
                )

            base_id = (
                contract["id"]
                if len(chunks) == 1
                else f"{contract['id']}:chunk-{chunk_index:04d}"
            )
            record_id = base_id
            duplicate_number = 2
            while record_id in used_ids:
                record_id = f"{base_id}:{duplicate_number}"
                duplicate_number += 1
            used_ids.add(record_id)
            rows.append(
                {
                    "id": record_id,
                    "contract_text": chunk,
                    "audit": audit_obj.model_dump(mode="json"),
                }
            )
    return rows


def write_jsonl(output_path: Path, rows: List[Dict]) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as output_file:
        for row in rows:
            output_file.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert CUAD lawyer labels to ContractAudit JSONL.")
    source_group = parser.add_mutually_exclusive_group(required=True)
    source_group.add_argument("--input", type=Path, help="Local CUAD JSON or JSONL file.")
    source_group.add_argument("--hugging-face", action="store_true", help="Download the official CUAD-QA archive.")
    parser.add_argument("--split", choices=["train", "test"], default="train")
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument("--max-chars", type=int, default=3500)
    parser.add_argument("--overlap", type=int, default=300)
    parser.add_argument("--output", type=Path, default=Path("data/raw_contracts.jsonl"))
    args = parser.parse_args()

    if args.timeout <= 0:
        parser.error("--timeout must be positive.")
    if args.max_chars <= 0 or args.overlap < 0 or args.overlap >= args.max_chars:
        parser.error("--max-chars must be positive and --overlap in [0, --max-chars).")
    try:
        payload = (
            _read_huggingface_json(args.split, args.timeout)
            if args.hugging_face
            else _read_local_json(args.input)
        )
        rows = convert_records(_iter_records(payload), args.max_chars, args.overlap)
        if not rows:
            raise ValueError("No contract records were found in the CUAD input.")
        write_jsonl(args.output, rows)
    except (OSError, ValueError, RuntimeError, zipfile.BadZipFile) as exc:
        parser.exit(1, f"Error: {exc}\n")

    print(f"Wrote {len(rows)} schema-validated contract audits to {args.output}.")


if __name__ == "__main__":
    main()
