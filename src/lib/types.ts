export type RiskLevel = "low" | "medium" | "high" | "critical";

export interface ClauseFinding {
  category: string;
  risk_level: RiskLevel;
  exact_quote: string;
  summary: string;
  recommended_action: string;
}

export interface ContractAudit {
  jurisdiction: string | null;
  overall_risk: RiskLevel;
  clauses: ClauseFinding[];
  missing_protections: string[];
  requires_legal_counsel: boolean;
}

export interface AuditResponse {
  valid: boolean;
  latency_ms: number;
  error: string | null;
  audit: ContractAudit | null;
  raw_output: string | null;
}
