"""Strict Pydantic v2 schemas for UK/US commercial contract clause auditing."""

from __future__ import annotations

from enum import Enum
from typing import List, Optional, Tuple
from pydantic import BaseModel, Field, ValidationError, field_validator


class RiskLevel(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class ClauseCategory(str, Enum):
    LIABILITY_CAP = "liability_cap"
    INDEMNITY = "indemnity"
    TERMINATION = "termination"
    AUTO_RENEWAL = "auto_renewal"
    IP_OWNERSHIP = "ip_ownership"
    DATA_PROTECTION = "data_protection"
    GOVERNING_LAW = "governing_law"
    PAYMENT_TERMS = "payment_terms"
    NON_SOLICITATION = "non_solicitation"
    CONFIDENTIALITY = "confidentiality"


class AuditedClause(BaseModel):
    category: ClauseCategory
    risk_level: RiskLevel
    exact_quote: str = Field(
        ...,
        min_length=5,
        description="Verbatim excerpt from the source contract supporting this finding.",
    )
    summary: str = Field(
        ...,
        min_length=10,
        max_length=280,
        description="Concise plain-English explanation of the clause obligation or exposure.",
    )
    recommended_action: str = Field(
        ...,
        min_length=5,
        max_length=220,
        description="Concrete redline or commercial review action.",
    )

    @field_validator("exact_quote", "summary", "recommended_action")
    @classmethod
    def strip_non_empty(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Field must not be blank or whitespace only.")
        return cleaned


class ContractAudit(BaseModel):
    jurisdiction: Optional[str] = Field(
        default=None,
        description="Detected governing jurisdiction (e.g., England & Wales, Delaware, New York).",
    )
    overall_risk: RiskLevel
    clauses: List[AuditedClause] = Field(default_factory=list)
    missing_protections: List[ClauseCategory] = Field(default_factory=list)
    requires_legal_counsel: bool = Field(
        ...,
        description="True if any clause is high/critical risk or materially deviates from SME norms.",
    )

    @field_validator("clauses")
    @classmethod
    def unique_categories_warning(cls, value: List[AuditedClause]) -> List[AuditedClause]:
        if len(value) > 20:
            raise ValueError("Too many extracted clauses; expected <= 20 focused findings.")
        return value


def validate_audit_json(raw_text: str) -> Tuple[Optional[ContractAudit], Optional[str]]:
    """Parse and strictly validate a raw LLM output string against ContractAudit.

    Returns (audit_obj, error_message). Strict mode intentionally rejects
    markdown fences or conversational preambles so SFT/DPO trains clean JSON only.
    """
    stripped = raw_text.strip()
    if stripped.startswith("```"):
        return None, "Output wrapped in markdown code fences instead of raw JSON."
    try:
        parsed = ContractAudit.model_validate_json(stripped)
        return parsed, None
    except ValidationError as exc:
        return None, f"Schema validation error: {exc.errors()[0]['msg']}"
    except Exception as exc:
        return None, f"JSON parse error: {exc}"
