import { Client } from "@gradio/client";
import { NextResponse } from "next/server";
import type { AuditResponse } from "@/lib/types";

export const maxDuration = 60;

const SPACE_ID = "ali1001/contract-auditor-api";
const RISK_LEVELS = new Set(["low", "medium", "high", "critical"]);

function errorResponse(message: string, status: number) {
  return NextResponse.json(
    {
      valid: false,
      latency_ms: 0,
      error: message,
      audit: null,
      raw_output: null,
    } satisfies AuditResponse,
    { status },
  );
}

function isContractAudit(value: unknown): boolean {
  if (!value || typeof value !== "object") return false;
  const audit = value as Record<string, unknown>;
  return (
    (typeof audit.jurisdiction === "string" || audit.jurisdiction === null) &&
    typeof audit.overall_risk === "string" &&
    RISK_LEVELS.has(audit.overall_risk) &&
    Array.isArray(audit.clauses) &&
    audit.clauses.every((clause: unknown) => {
      if (!clause || typeof clause !== "object") return false;
      const finding = clause as Record<string, unknown>;
      return (
        typeof finding.category === "string" &&
        typeof finding.risk_level === "string" &&
        RISK_LEVELS.has(finding.risk_level) &&
        typeof finding.exact_quote === "string" &&
        typeof finding.summary === "string" &&
        typeof finding.recommended_action === "string"
      );
    }) &&
    Array.isArray(audit.missing_protections) &&
    audit.missing_protections.every((item: unknown) => typeof item === "string") &&
    typeof audit.requires_legal_counsel === "boolean"
  );
}

function isAuditResponse(value: unknown): value is AuditResponse {
  if (!value || typeof value !== "object") return false;
  const response = value as Partial<AuditResponse>;
  return (
    typeof response.valid === "boolean" &&
    typeof response.latency_ms === "number" &&
    (typeof response.error === "string" || response.error === null) &&
    (typeof response.raw_output === "string" || response.raw_output === null) &&
    (response.audit === null || isContractAudit(response.audit))
  );
}

export async function POST(request: Request) {
  let body: unknown;
  try {
    body = await request.json();
  } catch {
    return errorResponse("Request body must be valid JSON.", 400);
  }

  if (!body || typeof body !== "object" || !("text" in body)) {
    return errorResponse("Request body must include a text string.", 400);
  }

  const text = (body as { text?: unknown }).text;
  if (typeof text !== "string" || !text.trim()) {
    return errorResponse("Contract text must be a non-empty string.", 400);
  }
  const normalizedText = text.trim();
  if (normalizedText.length > 5000) {
    return errorResponse("Contract text must not exceed 5,000 characters.", 400);
  }

  try {
    const client = await Client.connect(process.env.HF_SPACE_ID || SPACE_ID);
    const result = await client.predict<unknown[]>("/audit_contract", {
      contract_text: normalizedText,
    });
    const output = result.data[0];
    const response =
      typeof output === "string"
        ? (JSON.parse(output) as unknown)
        : output;

    if (!isAuditResponse(response)) {
      return errorResponse("The Hugging Face Space returned an unexpected response.", 502);
    }

    return NextResponse.json(response);
  } catch (error) {
    const detail = error instanceof Error ? error.message : "Unknown inference error.";
    console.error("Hugging Face Space audit request failed:", detail);
    return errorResponse(
      "The ZeroGPU Space may be waking from sleep or the request timed out. Please retry in a few moments.",
      502,
    );
  }
}
