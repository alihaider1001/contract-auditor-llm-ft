import type { AuditResponse, ContractAudit } from "@/lib/types";

export interface AuditSample {
  id: string;
  label: string;
  region: string;
  text: string;
  result: AuditResponse;
}

function sampleResult(audit: ContractAudit): AuditResponse {
  return {
    valid: true,
    latency_ms: 0,
    error: null,
    audit,
    raw_output: JSON.stringify(audit, null, 2),
  };
}

const englandExcerpt =
  "MASTER SERVICES AGREEMENT\n\nThis Master Services Agreement is governed by the laws of England and Wales. The initial term is twelve months. Thereafter, this Agreement automatically renews for successive twelve-month terms unless either party gives at least thirty days' written notice before the end of the then-current term.";

const liabilityExcerpt =
  "SERVICES AGREEMENT\n\nThe Supplier's aggregate liability arising under this Agreement will not exceed the fees paid or payable in the twelve months preceding the event giving rise to the claim. Each party will indemnify the other against third-party claims to the extent caused by its breach of this Agreement or infringement of a third party's intellectual property rights.";

export const AUDIT_SAMPLES: AuditSample[] = [
  {
    id: "england-renewal",
    label: "England & Wales MSA",
    region: "United Kingdom",
    text: englandExcerpt,
    result: sampleResult({
      jurisdiction: "England and Wales",
      overall_risk: "medium",
      clauses: [
        {
          category: "governing_law",
          risk_level: "low",
          exact_quote: "This Master Services Agreement is governed by the laws of England and Wales.",
          summary: "The agreement selects the law of England and Wales to govern its interpretation.",
          recommended_action: "Confirm the governing law is suitable for the parties and intended forum.",
        },
        {
          category: "auto_renewal",
          risk_level: "medium",
          exact_quote:
            "Thereafter, this Agreement automatically renews for successive twelve-month terms unless either party gives at least thirty days' written notice before the end of the then-current term.",
          summary: "Automatic annual renewal requires timely notice at least thirty days before each term ends.",
          recommended_action: "Track the notice deadline and consider whether a shorter renewal or opt-in is preferred.",
        },
      ],
      missing_protections: ["data_protection", "confidentiality"],
      requires_legal_counsel: false,
    }),
  },
  {
    id: "liability-indemnity",
    label: "Liability & indemnity",
    region: "United States",
    text: liabilityExcerpt,
    result: sampleResult({
      jurisdiction: null,
      overall_risk: "medium",
      clauses: [
        {
          category: "liability_cap",
          risk_level: "medium",
          exact_quote:
            "The Supplier's aggregate liability arising under this Agreement will not exceed the fees paid or payable in the twelve months preceding the event giving rise to the claim.",
          summary: "Supplier liability is capped at fees paid or payable during the prior twelve months.",
          recommended_action: "Review cap scope, exclusions, and any separate cap for higher-risk claims.",
        },
        {
          category: "indemnity",
          risk_level: "medium",
          exact_quote:
            "Each party will indemnify the other against third-party claims to the extent caused by its breach of this Agreement or infringement of a third party's intellectual property rights.",
          summary: "Mutual indemnities cover third-party claims caused by breach or IP infringement.",
          recommended_action: "Clarify defense control, notice duties, settlement approval, and cap treatment.",
        },
      ],
      missing_protections: ["governing_law", "data_protection"],
      requires_legal_counsel: false,
    }),
  },
];
