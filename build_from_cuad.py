"""Generate schema-validated contract audits from local or remote source data."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Tuple
from urllib import request

from schemas import ContractAudit, validate_audit_json

SYSTEM_PROMPT = (
    "You are a commercial contract auditing assistant for UK and US SMEs. "
    "Analyze each provided contract excerpt. Return only a JSON object with an 'items' array; "
    "each item must contain its input 'id' and an 'audit' object matching this schema: "
    f"{json.dumps(ContractAudit.model_json_schema(), ensure_ascii=False)}. "
    "Do not include markdown fences, greetings, commentary, or extra item properties."
)


def _read_source(source: str, timeout: int) -> object:
    if source.startswith(("http://", "https://")):
        with request.urlopen(source, timeout=timeout) as response:
            text = response.read().decode("utf-8")
    else:
        text = Path(source).read_text(encoding="utf-8")

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        records = []
        for line_number, line in enumerate(text.splitlines(), start=1):
            if line.strip():
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSON on input line {line_number}: {exc}") from exc
        if not records:
            raise ValueError("Input contains no JSON records.")
        return records


def _source_records(payload: object) -> Iterable[Tuple[str, str]]:
    if isinstance(payload, dict) and isinstance(payload.get("data"), list):
        for contract_index, contract in enumerate(payload["data"]):
            if not isinstance(contract, dict):
                raise ValueError(f"CUAD data item {contract_index} is not an object.")
            title = str(contract.get("title") or contract_index)
            paragraphs = contract.get("paragraphs")
            if not isinstance(paragraphs, list):
                raise ValueError(f"CUAD contract {title!r} has no paragraphs list.")
            for paragraph_index, paragraph in enumerate(paragraphs):
                if not isinstance(paragraph, dict) or not isinstance(paragraph.get("context"), str):
                    raise ValueError(
                        f"CUAD paragraph {paragraph_index} in {title!r} has no text context."
                    )
                yield f"{title}:{paragraph_index}", paragraph["context"]
        return

    if isinstance(payload, dict):
        payload = [payload]
    if not isinstance(payload, list):
        raise ValueError("Input must be JSONL records, a JSON record list, or native CUAD JSON.")

    for record_index, record in enumerate(payload):
        if not isinstance(record, dict):
            raise ValueError(f"Input record {record_index} is not an object.")
        text = record.get("contract_text", record.get("text"))
        if not isinstance(text, str):
            raise ValueError(f"Input record {record_index} must contain string contract_text or text.")
        yield str(record.get("id", record_index)), text


def _split_excerpt(text: str, max_chars: int) -> List[str]:
    remaining = text.strip()
    excerpts: List[str] = []
    while remaining:
        if len(remaining) <= max_chars:
            excerpts.append(remaining)
            break
        end = remaining.rfind(" ", 0, max_chars + 1)
        if end <= 0:
            end = max_chars
        excerpts.append(remaining[:end].strip())
        remaining = remaining[end:].strip()
    return excerpts


def load_excerpts(source: str, timeout: int, max_chars: int) -> List[Dict[str, str]]:
    """Load JSONL/JSON records or CUAD JSON, splitting long contracts into stable excerpts."""
    records = _source_records(_read_source(source, timeout))
    excerpts: List[Dict[str, str]] = []
    seen_ids = set()
    for record_id, contract_text in records:
        for chunk_index, excerpt in enumerate(_split_excerpt(contract_text, max_chars)):
            excerpt_id = f"{record_id}:{chunk_index}"
            if excerpt_id in seen_ids:
                raise ValueError(f"Duplicate input record ID: {excerpt_id}")
            seen_ids.add(excerpt_id)
            excerpts.append({"id": excerpt_id, "contract_text": excerpt})
    return excerpts


def call_teacher(
    base_url: str,
    api_key: str,
    model: str,
    excerpts: List[Dict[str, str]],
    timeout: int,
) -> str:
    url = base_url.rstrip("/") + "/chat/completions"
    payload = {
        "model": model,
        "temperature": 0.0,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": json.dumps({"items": excerpts}, ensure_ascii=False),
            },
        ],
    }
    req = request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    with request.urlopen(req, timeout=timeout) as response:
        data = json.loads(response.read().decode("utf-8"))
    content = data["choices"][0]["message"]["content"]
    if not isinstance(content, str):
        raise ValueError("Teacher response content is not a string.")
    return content


def _load_completed_ids(output_path: Path, progress_path: Path) -> set[str]:
    completed = set()
    if output_path.exists():
        with output_path.open("r", encoding="utf-8") as output_file:
            for line_number, line in enumerate(output_file, start=1):
                if not line.strip():
                    continue
                row = json.loads(line)
                audit = row.get("audit")
                audit_json = audit if isinstance(audit, str) else json.dumps(audit, ensure_ascii=False)
                audit_obj, error = validate_audit_json(audit_json)
                if error is not None or audit_obj is None:
                    raise ValueError(f"Invalid existing output at {output_path}:{line_number}: {error}")
                completed.add(str(row["id"]))
    if progress_path.exists():
        with progress_path.open("r", encoding="utf-8") as progress_file:
            for line_number, line in enumerate(progress_file, start=1):
                if not line.strip():
                    continue
                progress = json.loads(line)
                if not isinstance(progress.get("id"), str):
                    raise ValueError(f"Invalid progress record at {progress_path}:{line_number}.")
                completed.add(progress["id"])
    return completed


def _append_progress(progress_file, record_id: str, status: str) -> None:
    progress_file.write(json.dumps({"id": record_id, "status": status}) + "\n")
    progress_file.flush()


def _decode_batch_output(raw_output: str, expected_ids: set[str]) -> Dict[str, object]:
    result = json.loads(raw_output)
    if not isinstance(result, dict) or not isinstance(result.get("items"), list):
        raise ValueError("Teacher response must be a JSON object with an items array.")

    audits: Dict[str, object] = {}
    for item in result["items"]:
        if not isinstance(item, dict) or not isinstance(item.get("id"), str):
            raise ValueError("Each teacher response item must contain a string id.")
        record_id = item["id"]
        if record_id not in expected_ids or record_id in audits:
            raise ValueError(f"Teacher response contains an unexpected or duplicate id: {record_id!r}.")
        audits[record_id] = item.get("audit")
    return audits


def build(
    excerpts: List[Dict[str, str]],
    output_path: Path,
    base_url: str,
    api_key: str,
    model: str,
    timeout: int,
    batch_size: int,
    resume: bool,
) -> Tuple[int, int, int]:
    progress_path = output_path.with_suffix(output_path.suffix + ".progress.jsonl")
    if resume:
        completed = _load_completed_ids(output_path, progress_path)
        output_mode = "a"
        progress_mode = "a"
    else:
        completed = set()
        output_mode = "w"
        progress_mode = "w"

    output_path.parent.mkdir(parents=True, exist_ok=True)
    valid_count = invalid_count = skipped_count = 0
    with output_path.open(output_mode, encoding="utf-8") as output_file, progress_path.open(
        progress_mode, encoding="utf-8"
    ) as progress_file:
        for batch_start in range(0, len(excerpts), batch_size):
            batch = excerpts[batch_start : batch_start + batch_size]
            pending = [excerpt for excerpt in batch if excerpt["id"] not in completed]
            skipped_count += len(batch) - len(pending)
            if not pending:
                continue

            try:
                raw_output = call_teacher(base_url, api_key, model, pending, timeout)
                audits = _decode_batch_output(raw_output, {row["id"] for row in pending})
            except (OSError, ValueError, KeyError, IndexError, TypeError) as exc:
                raise RuntimeError(
                    f"Teacher request failed for batch starting at {pending[0]['id']!r}; "
                    "completed rows are saved. Rerun with --resume to continue."
                ) from exc

            for excerpt in pending:
                record_id = excerpt["id"]
                raw_audit = audits.get(record_id)
                if isinstance(raw_audit, dict):
                    raw_audit = json.dumps(raw_audit, ensure_ascii=False)
                if not isinstance(raw_audit, str):
                    raw_audit = ""
                audit_obj, error = validate_audit_json(raw_audit)
                if error is None and audit_obj is not None:
                    row = {
                        "id": record_id,
                        "contract_text": excerpt["contract_text"],
                        "audit": audit_obj.model_dump(mode="json"),
                    }
                    output_file.write(json.dumps(row, ensure_ascii=False) + "\n")
                    output_file.flush()
                    _append_progress(progress_file, record_id, "valid")
                    valid_count += 1
                else:
                    _append_progress(progress_file, record_id, "invalid")
                    invalid_count += 1
                    print(f"Skipping invalid audit {record_id!r}: {error}", file=sys.stderr)

                completed.add(record_id)
    return valid_count, invalid_count, skipped_count


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Generate ContractAudit JSONL from local/remote excerpts or CUAD JSON."
    )
    parser.add_argument("--input", required=True, help="Local path or HTTP(S) URL to JSONL/JSON input.")
    parser.add_argument("--output", type=Path, default=Path("raw_contracts.jsonl"))
    parser.add_argument("--base-url", required=True, help="OpenAI-compatible API base URL.")
    parser.add_argument("--model", required=True, help="Teacher model name.")
    parser.add_argument("--api-key-env", default="OPENAI_API_KEY")
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument("--batch-size", type=int, default=8, help="Excerpts processed before advancing.")
    parser.add_argument("--max-chars", type=int, default=12000, help="Maximum characters per excerpt.")
    parser.add_argument("--resume", action="store_true", help="Skip IDs already in output/progress files.")
    args = parser.parse_args()

    if args.timeout <= 0 or args.batch_size <= 0 or args.max_chars <= 0:
        parser.error("--timeout, --batch-size, and --max-chars must be positive.")
    try:
        excerpts = load_excerpts(args.input, args.timeout, args.max_chars)
        if not excerpts:
            raise ValueError("No non-empty contract excerpts were found in the input.")
        valid, invalid, skipped = build(
            excerpts=excerpts,
            output_path=args.output,
            base_url=args.base_url,
            api_key=os.getenv(args.api_key_env, "local-dev-key"),
            model=args.model,
            timeout=args.timeout,
            batch_size=args.batch_size,
            resume=args.resume,
        )
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"Error: {exc}\n")

    print(f"Saved {valid} valid audits; dropped {invalid} invalid responses; skipped {skipped} completed IDs.")
    print(f"Output: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
