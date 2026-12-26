"use client";

import { ChangeEvent, DragEvent, useMemo, useRef, useState } from "react";
import { chunkContract } from "@/lib/chunking";
import { AUDIT_SAMPLES } from "@/lib/samples";
import type { AuditResponse, RiskLevel } from "@/lib/types";

type ReportTab = "findings" | "highlighted" | "json";

const benchmarkRows = [
  {
    model: "Base Qwen2.5-7B-Instruct",
    json: "0.0%",
    f1: "0.0",
    risk: "0.0%",
    latency: "37,862.1 ms",
    status: "Baseline",
  },
  {
    model: "Qwen2.5-7B SFT (QLoRA)",
    json: "99.15%",
    f1: "0.8194",
    risk: "68.64%",
    latency: "31,923.0 ms",
    status: "Live model",
    recommended: true,
  },
  {
    model: "Qwen2.5-7B SFT + DPO",
    json: "99.15%",
    f1: "0.7407",
    risk: "61.02%",
    latency: "30,389.9 ms",
    status: "Ablation",
  },
];

const riskColors: Record<RiskLevel, string> = {
  low: "risk-low",
  medium: "risk-medium",
  high: "risk-high",
  critical: "risk-critical",
};

function RiskBadge({ risk }: { risk: RiskLevel }) {
  return <span className={`risk-pill ${riskColors[risk]}`}>{risk}</span>;
}

function StatusMark({ valid }: { valid: boolean }) {
  return (
    <span
      className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-1 text-[10px] font-semibold ${
        valid
          ? "border-emerald-200 bg-emerald-50 text-emerald-800"
          : "border-rose-200 bg-rose-50 text-rose-800"
      }`}
    >
      <span className={`h-1.5 w-1.5 rounded-full ${valid ? "bg-emerald-600" : "bg-rose-600"}`} />
      {valid ? "Valid JSON" : "Invalid JSON"}
    </span>
  );
}

export default function Home() {
  const [text, setText] = useState("");
  const [chunkEdits, setChunkEdits] = useState<Record<number, string>>({});
  const [activeChunk, setActiveChunk] = useState(0);
  const [selectedSampleId, setSelectedSampleId] = useState(AUDIT_SAMPLES[0].id);
  const [response, setResponse] = useState<AuditResponse | null>(null);
  const [reportText, setReportText] = useState("");
  const [activeTab, setActiveTab] = useState<ReportTab>("findings");
  const [loading, setLoading] = useState(false);
  const [uploadError, setUploadError] = useState("");
  const [copyLabel, setCopyLabel] = useState("Copy JSON");
  const [dragging, setDragging] = useState(false);
  const fileInputRef = useRef<HTMLInputElement>(null);

  const chunks = useMemo(() => chunkContract(text), [text]);
  const currentChunk = chunks[activeChunk] ?? "";
  const auditText = chunkEdits[activeChunk] ?? currentChunk;
  const audit = response?.audit;

  function chooseSample(id: string) {
    const sample = AUDIT_SAMPLES.find((item) => item.id === id);
    if (!sample) return;
    setSelectedSampleId(id);
    setText(sample.text);
    setChunkEdits({});
    setActiveChunk(0);
    setUploadError("");
  }

  function updateChunk(value: string) {
    if (chunks.length <= 1) {
      setText(value);
      setChunkEdits({});
    } else {
      setChunkEdits((previous) => ({ ...previous, [activeChunk]: value }));
    }
  }

  async function loadFile(file?: File) {
    if (!file) return;
    if (!file.name.toLowerCase().endsWith(".txt")) {
      setUploadError("Please choose a plain-text .txt file.");
      return;
    }
    try {
      const contents = await file.text();
      if (!contents.trim()) {
        setUploadError("That file is empty. Choose a .txt file with contract text.");
        return;
      }
      setText(contents);
      setChunkEdits({});
      setActiveChunk(0);
      setSelectedSampleId("");
      setUploadError("");
    } catch {
      setUploadError("Could not read that file. Please try another .txt file.");
    }
  }

  function handleFileChange(event: ChangeEvent<HTMLInputElement>) {
    void loadFile(event.target.files?.[0]);
  }

  function handleDrop(event: DragEvent<HTMLLabelElement>) {
    event.preventDefault();
    setDragging(false);
    void loadFile(event.dataTransfer.files[0]);
  }

  async function auditLive() {
    if (!auditText.trim()) {
      setUploadError("Add or choose contract text before starting an audit.");
      return;
    }
    setLoading(true);
    setUploadError("");
    setResponse(null);
    setReportText(auditText);
    setActiveTab("findings");
    try {
      const result = await fetch("/api/audit", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text: auditText }),
      });
      const data = (await result.json()) as AuditResponse;
      setResponse(data);
    } catch {
      setResponse({
        valid: false,
        latency_ms: 0,
        error: "Could not reach the audit service. Please try again.",
        audit: null,
        raw_output: null,
      });
    } finally {
      setLoading(false);
    }
  }

  function loadInstantSample() {
    const sample = AUDIT_SAMPLES.find((item) => item.id === selectedSampleId) ?? AUDIT_SAMPLES[0];
    setText(sample.text);
    setChunkEdits({});
    setActiveChunk(0);
    setReportText(sample.text);
    setResponse(sample.result);
    setActiveTab("findings");
    setUploadError("");
  }

  async function copyJson() {
    const json = JSON.stringify(response?.audit ?? {}, null, 2);
    try {
      await navigator.clipboard.writeText(json);
      setCopyLabel("Copied");
      window.setTimeout(() => setCopyLabel("Copy JSON"), 1600);
    } catch {
      setCopyLabel("Copy unavailable");
      window.setTimeout(() => setCopyLabel("Copy JSON"), 2000);
    }
  }

  function renderHighlightedText() {
    if (!audit || !reportText) return null;
    const clauses = [...audit.clauses]
      .filter((clause) => clause.exact_quote)
      .sort((left, right) => reportText.indexOf(left.exact_quote) - reportText.indexOf(right.exact_quote));
    const parts: React.ReactNode[] = [];
    let cursor = 0;
    clauses.forEach((clause, index) => {
      const quoteStart = reportText.indexOf(clause.exact_quote, cursor);
      if (quoteStart < 0) return;
      if (quoteStart > cursor) parts.push(reportText.slice(cursor, quoteStart));
      parts.push(
        <mark
          className={`risk-highlight-${clause.risk_level} rounded px-0.5`}
          key={`${clause.category}-${index}`}
          title={clause.category}
        >
          {reportText.slice(quoteStart, quoteStart + clause.exact_quote.length)}
        </mark>,
      );
      cursor = quoteStart + clause.exact_quote.length;
    });
    if (cursor < reportText.length) parts.push(reportText.slice(cursor));
    return parts;
  }

  const tabButton = (tab: ReportTab, label: string) => (
    <button
      aria-pressed={activeTab === tab}
      className={`focus-ring rounded-full px-3 py-1.5 text-[11px] font-semibold transition ${
        activeTab === tab
          ? "bg-[#111C2D] text-white shadow-sm"
          : "text-[#626773] hover:bg-[#f1f0ec] hover:text-[#111C2D]"
      }`}
      key={tab}
      onClick={() => setActiveTab(tab)}
      type="button"
    >
      {label}
    </button>
  );

  return (
    <div className="page-shell">
      <header className="topbar">
        <div className="mx-auto flex h-[62px] max-w-[1480px] items-center justify-between px-5 sm:px-8">
          <a aria-label="Contract Auditor home" className="flex items-center gap-3" href="#">
            <span className="flex h-8 w-8 items-center justify-center rounded-[9px] bg-[#111C2D] text-white">
              <svg aria-hidden="true" fill="none" height="17" viewBox="0 0 20 20" width="17">
                <path d="M5 2.75h7l3 3v11.5H5z" stroke="currentColor" strokeWidth="1.25" />
                <path d="M12 2.75v3h3M7.5 9h5M7.5 11.75h5M7.5 14.5h3" stroke="currentColor" strokeWidth="1.25" />
              </svg>
            </span>
            <span className="flex items-baseline gap-2">
              <span className="serif text-[20px] font-medium tracking-[-0.035em] text-[#111C2D]">
                Contract Auditor
              </span>
              <span className="hidden text-[10px] font-medium tracking-[0.08em] text-[#85858a] sm:inline">
                AI CLAUSE REVIEW
              </span>
            </span>
          </a>
          <nav aria-label="Project links" className="flex items-center gap-2 sm:gap-3">
            <a className="hidden rounded-full px-2.5 py-1.5 text-[11px] font-medium text-[#646873] hover:text-[#111C2D] sm:inline-flex" href="https://github.com/alihaider1001/contract-auditor-llm-ft" rel="noreferrer" target="_blank">GitHub</a>
            <a className="hidden rounded-full px-2.5 py-1.5 text-[11px] font-medium text-[#646873] hover:text-[#111C2D] md:inline-flex" href="https://huggingface.co/ali1001/contract-auditor-qwen2.5-7b-sft" rel="noreferrer" target="_blank">HF Model</a>
            <a className="inline-flex items-center gap-2 rounded-full border border-[#dce5dd] bg-[#f7fbf7] px-3 py-1.5 text-[10px] font-semibold text-[#35674b] hover:bg-[#eef7ef]" href="https://huggingface.co/spaces/ali1001/contract-auditor-api" rel="noreferrer" target="_blank">
              <span className="h-1.5 w-1.5 rounded-full bg-[#4d9568]" />
              Live ZeroGPU
            </a>
          </nav>
        </div>
      </header>

      <main className="mx-auto max-w-[1480px] px-5 pb-10 pt-5 sm:px-8 sm:pt-6">
        <section className="mb-5 flex flex-wrap items-end justify-between gap-3">
          <div>
            <p className="mb-1 text-[10px] font-semibold uppercase tracking-[0.18em] text-[#85858a]">Contract intelligence · CUAD fine-tuned</p>
            <h1 className="serif text-[28px] leading-tight tracking-[-0.035em] text-[#111C2D] sm:text-[32px]">
              Review the clauses that matter.
            </h1>
            <p className="mt-1 text-[12px] text-[#626773] sm:text-[13px]">
              A first-pass review of risk, key terms, and protections in your contract excerpt.
            </p>
          </div>
          <span className="hidden rounded-full border border-[#e6e3dc] bg-white px-3 py-1.5 text-[10px] font-medium text-[#747781] md:inline-flex">
            Informational review · Not legal advice
          </span>
        </section>

        <section aria-label="Contract audit workspace" className="grid gap-4 lg:grid-cols-2">
          <section className="surface workspace-card workspace-column flex min-h-[530px] flex-col overflow-hidden lg:h-[min(60vh,570px)]" style={{ minHeight: 530 }}>
            <div className="flex items-center justify-between border-b border-[#efede8] px-5 py-3.5">
              <div>
                <h2 className="text-[12px] font-semibold text-[#202b3b]">Document</h2>
                <p className="mt-0.5 text-[10px] text-[#8a8b90]">Plain-text excerpt for review</p>
              </div>
              <label
                className={`focus-ring inline-flex cursor-pointer items-center gap-2 rounded-lg border px-3 py-2 text-[10px] font-semibold transition ${
                  dragging ? "border-[#7188a4] bg-[#f0f4f8]" : "border-[#e6e3dc] bg-white text-[#515866] hover:bg-[#f8f7f4]"
                }`}
                onDragLeave={() => setDragging(false)}
                onDragOver={(event) => {
                  event.preventDefault();
                  setDragging(true);
                }}
                onDrop={handleDrop}
              >
                <svg aria-hidden="true" fill="none" height="13" viewBox="0 0 16 16" width="13">
                  <path d="M8 10.5V2.75m0 0L5.25 5.5M8 2.75l2.75 2.75M3 9.75v3h10v-3" stroke="currentColor" strokeLinecap="round" strokeLinejoin="round" strokeWidth="1.3" />
                </svg>
                Upload .txt
                <input accept=".txt,text/plain" className="sr-only" onChange={handleFileChange} ref={fileInputRef} type="file" />
              </label>
            </div>

            <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[#f1efea] px-5 py-2.5">
              <div className="flex flex-wrap items-center gap-1.5">
                {AUDIT_SAMPLES.map((sample) => (
                  <button
                    className={`focus-ring rounded-full border px-2.5 py-1.5 text-[10px] font-medium transition ${
                      selectedSampleId === sample.id
                        ? "border-[#cfd8e2] bg-[#f1f4f7] text-[#213149]"
                        : "border-transparent text-[#757983] hover:border-[#e6e3dc] hover:bg-[#faf9f6]"
                    }`}
                    key={sample.id}
                    onClick={() => chooseSample(sample.id)}
                    type="button"
                  >
                    {sample.label}
                  </button>
                ))}
              </div>
              {chunks.length > 1 && (
                <label className="flex items-center gap-2 text-[10px] text-[#747781]">
                  Chunk
                  <select
                    className="focus-ring rounded-md border border-[#e6e3dc] bg-white px-2 py-1.5 text-[10px] font-medium text-[#384253]"
                    onChange={(event) => setActiveChunk(Number(event.target.value))}
                    value={activeChunk}
                  >
                    {chunks.map((_, index) => (
                      <option key={index} value={index}>{index + 1} of {chunks.length}</option>
                    ))}
                  </select>
                </label>
              )}
            </div>

            <div className="flex min-h-0 flex-1 flex-col px-5 pb-3 pt-3">
              <div className="mb-2 flex items-center justify-between">
                <span className="text-[9px] font-semibold uppercase tracking-[0.14em] text-[#9a9ba0]">Contract excerpt</span>
                <span className="mono text-[9px] text-[#9a9ba0]">{auditText.length.toLocaleString()} chars</span>
              </div>
              <textarea
                aria-label="Editable contract excerpt"
                className="document-editor serif focus-ring min-h-[270px] w-full flex-1 resize-none rounded-lg border border-[#e8e5de] bg-[#fdfcf9] px-4 py-3 text-[15px] leading-[1.75] text-[#303743] placeholder:text-[#b0ada6] lg:min-h-0"
                onChange={(event) => updateChunk(event.target.value)}
                placeholder="Paste an excerpt or select a sample to begin…"
                value={auditText}
              />
              {uploadError && <p className="mt-2 text-[10px] font-medium text-rose-700">{uploadError}</p>}
              <div className="mt-3 flex items-center justify-between text-[9px] text-[#92939a]">
                <span>Chunks at 3,500 characters · 300-character overlap</span>
                <span>{chunks.length || 0} {chunks.length === 1 ? "chunk" : "chunks"}</span>
              </div>
            </div>

            <div className="mt-auto flex flex-wrap items-center gap-2 border-t border-[#efede8] bg-white/95 px-5 py-3">
              <button
                className="focus-ring inline-flex min-h-10 flex-1 items-center justify-center gap-2 rounded-lg bg-[#111C2D] px-4 py-2.5 text-[11px] font-semibold text-white shadow-sm transition hover:bg-[#202d40] disabled:cursor-not-allowed disabled:opacity-65"
                disabled={loading}
                onClick={() => void auditLive()}
                type="button"
              >
                {loading ? (
                  <>
                    <span className="h-3.5 w-3.5 animate-spin rounded-full border-2 border-white/40 border-t-white" />
                    Waking GPU… ~8–15s
                  </>
                ) : (
                  <>
                    Audit Live (ZeroGPU)
                    <svg aria-hidden="true" fill="none" height="14" viewBox="0 0 16 16" width="14">
                      <path d="M3 8h9m-3.5-3.5L12 8l-3.5 3.5" stroke="currentColor" strokeLinecap="round" strokeLinejoin="round" strokeWidth="1.4" />
                    </svg>
                  </>
                )}
              </button>
              <button
                className="focus-ring min-h-10 rounded-lg border border-[#e6e3dc] bg-white px-3.5 py-2.5 text-[10px] font-semibold text-[#535b68] transition hover:bg-[#f8f7f4]"
                onClick={loadInstantSample}
                type="button"
              >
                Load Instant Sample
              </button>
            </div>
          </section>

          <section className="surface workspace-card workspace-column flex min-h-[530px] flex-col overflow-hidden lg:h-[min(60vh,570px)]" style={{ minHeight: 530 }}>
            <div className="flex flex-wrap items-center justify-between gap-x-3 gap-y-2 border-b border-[#efede8] px-5 py-3.5">
              <div className="flex items-center gap-2">
                <h2 className="text-[12px] font-semibold text-[#202b3b]">Audit Report</h2>
                {response && <StatusMark valid={response.valid} />}
              </div>
              {response && (
                <div className="flex flex-wrap items-center gap-1.5">
                  <span className="mono rounded-full border border-[#ebe8e1] bg-[#faf9f6] px-2.5 py-1 text-[9px] text-[#5f6570]">
                    {response.latency_ms.toLocaleString()} ms
                  </span>
                  {audit?.jurisdiction && (
                    <span className="rounded-full border border-[#e6e3dc] bg-white px-2.5 py-1 text-[9px] font-medium text-[#656b76]">
                      {audit.jurisdiction}
                    </span>
                  )}
                  {audit && <RiskBadge risk={audit.overall_risk} />}
                  {audit?.requires_legal_counsel && (
                    <span className="rounded-full border border-[#f2d5d9] bg-[#fff4f4] px-2 py-1 text-[9px] font-semibold text-[#913c4c]">
                      Counsel review
                    </span>
                  )}
                </div>
              )}
              {response && !audit && response.error && (
                <span className="w-full text-[10px] text-rose-700">{response.error}</span>
              )}
            </div>

            <div className="flex items-center justify-between border-b border-[#f1efea] px-5 py-2.5">
              <div aria-label="Report views" className="flex items-center gap-1 rounded-full bg-[#f4f3ef] p-1" role="tablist">
                {tabButton("findings", "Findings")}
                {tabButton("highlighted", "Highlighted Text")}
                {tabButton("json", "Raw JSON")}
              </div>
              {activeTab === "json" && response && (
                <button className="focus-ring rounded-md px-2 py-1 text-[10px] font-semibold text-[#535b68] hover:bg-[#f5f4f0]" onClick={() => void copyJson()} type="button">
                  {copyLabel}
                </button>
              )}
            </div>

            <div className="scrollbar-thin min-h-0 flex-1 overflow-y-auto p-4 sm:p-5">
              {!response ? (
                <div className="flex h-full min-h-[330px] flex-col justify-center rounded-xl border border-dashed border-[#dedbd3] bg-[#fdfcf9] px-6 py-7">
                  <div className="mb-5 flex h-10 w-10 items-center justify-center rounded-xl border border-[#e8e4db] bg-white text-[#53647a]">
                    <svg aria-hidden="true" fill="none" height="19" viewBox="0 0 20 20" width="19">
                      <path d="M5 3.25h7l3 3v10.5H5z" stroke="currentColor" strokeWidth="1.2" />
                      <path d="M12 3.25v3h3M7.5 9h5M7.5 11.75h5M7.5 14.5h2.5" stroke="currentColor" strokeWidth="1.2" />
                    </svg>
                  </div>
                  <h3 className="serif text-[21px] tracking-[-0.02em] text-[#1d2939]">Your review will appear here.</h3>
                  <p className="mt-1 max-w-[390px] text-[11px] leading-5 text-[#757983]">
                    Run a live audit or load a pre-computed sample to explore the report.
                  </p>
                  <ol className="mt-6 grid gap-2.5 sm:grid-cols-3">
                    {[
                      ["01", "Upload or pick a sample"],
                      ["02", "Click Audit Live"],
                      ["03", "Inspect verbatim quotes"],
                    ].map(([number, label]) => (
                      <li className="rounded-lg border border-[#eeece6] bg-white px-3 py-2.5" key={number}>
                        <span className="mono text-[9px] text-[#a19e96]">{number}</span>
                        <p className="mt-1 text-[10px] font-medium leading-4 text-[#555d69]">{label}</p>
                      </li>
                    ))}
                  </ol>
                </div>
              ) : activeTab === "findings" ? (
                audit ? (
                  <div className="space-y-3">
                    {audit.clauses.length ? audit.clauses.map((clause, index) => (
                      <article className={`finding-card risk-${clause.risk_level}-stripe`} key={`${clause.category}-${index}`}>
                        <div className="flex flex-wrap items-center justify-between gap-2">
                          <h3 className="text-[12px] font-semibold text-[#202b3b]">{clause.category.replaceAll("_", " ")}</h3>
                          <RiskBadge risk={clause.risk_level} />
                        </div>
                        <p className="mt-2 text-[11px] leading-[1.6] text-[#59616d]">{clause.summary}</p>
                        <div className="recommended-block mt-3 px-3 py-2">
                          <p className="text-[8px] font-bold uppercase tracking-[0.12em] text-[#83868d]">Recommended action</p>
                          <p className="mt-1 text-[10px] leading-[1.55] text-[#4c5562]">{clause.recommended_action}</p>
                        </div>
                        <blockquote className="serif mt-3 border-l-2 border-[#d9d4c9] pl-3 text-[12px] italic leading-[1.6] text-[#555b64]">
                          “{clause.exact_quote}”
                        </blockquote>
                      </article>
                    )) : (
                      <div className="rounded-xl border border-[#e6e3dc] bg-[#fdfcf9] p-5 text-[11px] leading-5 text-[#626773]">
                        No clause findings were returned for this excerpt.
                      </div>
                    )}
                    {audit.missing_protections.length > 0 && (
                      <div className="rounded-xl border border-[#e6e3dc] bg-[#faf9f6] px-4 py-3">
                        <h3 className="text-[10px] font-semibold text-[#394352]">Potentially missing protections</h3>
                        <div className="mt-2 flex flex-wrap gap-1.5">
                          {audit.missing_protections.map((item) => (
                            <span className="rounded-full border border-[#e6e3dc] bg-white px-2.5 py-1 text-[9px] text-[#666b74]" key={item}>
                              {item.replaceAll("_", " ")}
                            </span>
                          ))}
                        </div>
                      </div>
                    )}
                  </div>
                ) : (
                  <div className="rounded-xl border border-rose-200 bg-rose-50/60 p-5 text-[11px] leading-5 text-rose-800">
                    {response.error ?? "The response did not contain a valid audit."}
                  </div>
                )
              ) : activeTab === "highlighted" ? (
                audit ? (
                  <article className="highlight-paper serif whitespace-pre-wrap rounded-xl border border-[#e9e5db] px-5 py-5 text-[15px] leading-[1.9] text-[#343b45]">
                    {renderHighlightedText()}
                  </article>
                ) : (
                  <div className="rounded-xl border border-[#e6e3dc] bg-[#faf9f6] p-5 text-[11px] text-[#626773]">No contract text is available to highlight.</div>
                )
              ) : (
                <pre className="mono scrollbar-thin h-full min-h-[300px] overflow-auto rounded-xl border border-[#e8e5de] bg-[#faf9f6] p-4 text-[10px] leading-[1.7] text-[#364152]">
                  {JSON.stringify(response.audit ?? { error: response.error }, null, 2)}
                </pre>
              )}
            </div>
          </section>
        </section>

        <section className="mt-7" aria-labelledby="benchmark-title">
          <div className="mb-3 flex flex-wrap items-end justify-between gap-2">
            <div>
              <p className="text-[9px] font-semibold uppercase tracking-[0.17em] text-[#85858a]">Held-out CUAD evaluation · n=118</p>
              <h2 className="serif mt-0.5 text-[21px] tracking-[-0.02em] text-[#182436]" id="benchmark-title">
                Model comparison
              </h2>
            </div>
            <span className="mono text-[9px] text-[#8b8b8d]">Strict JSON · no fence stripping</span>
          </div>
          <div className="surface overflow-x-auto">
            <table className="w-full min-w-[760px] border-collapse text-left">
              <thead>
                <tr className="border-b border-[#ece9e2] bg-[#fcfbf8] text-[9px] font-semibold uppercase tracking-[0.08em] text-[#85858a]">
                  <th className="px-4 py-3">Model</th>
                  <th className="px-3 py-3">Strict JSON Pass</th>
                  <th className="px-3 py-3">Clause F1</th>
                  <th className="px-3 py-3">Risk Accuracy</th>
                  <th className="px-3 py-3">p95 Latency</th>
                  <th className="px-4 py-3">Status</th>
                </tr>
              </thead>
              <tbody>
                {benchmarkRows.map((row) => (
                  <tr className={`border-b border-[#f0eee9] last:border-0 ${row.recommended ? "bg-[#f8fafc]" : ""}`} key={row.model}>
                    <td className="px-4 py-3 text-[11px] font-semibold text-[#283446]">
                      {row.model}
                      {row.recommended && <span className="ml-2 rounded-full border border-[#d9e3ed] bg-white px-2 py-0.5 text-[8px] font-semibold text-[#46627f]">Recommended</span>}
                    </td>
                    <td className="mono px-3 py-3 text-[10px] text-[#515966]">{row.json}</td>
                    <td className="mono px-3 py-3 text-[10px] text-[#515966]">{row.f1}</td>
                    <td className="mono px-3 py-3 text-[10px] text-[#515966]">{row.risk}</td>
                    <td className="mono px-3 py-3 text-[10px] text-[#515966]">{row.latency}</td>
                    <td className="px-4 py-3">
                      <span className={`rounded-full px-2.5 py-1 text-[9px] font-semibold ${row.recommended ? "bg-[#eaf2ed] text-[#35674b]" : "bg-[#f2f1ed] text-[#777a80]"}`}>
                        {row.status}
                      </span>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <p className="mt-2.5 max-w-4xl text-[10px] leading-[1.6] text-[#777a80]">
            DPO is shown as an ablation: it was faster at p95, but its clause F1 and risk accuracy regressed. Easy synthetic format negatives saturated the DPO reward accuracy signal, so the SFT checkpoint remains the live model.
          </p>
        </section>

        <footer className="mt-7 flex flex-wrap items-center justify-between gap-2 border-t border-[#e6e3dc] pt-4 text-[9px] text-[#85858a]">
          <span>First-pass AI review for portfolio demonstration — not legal advice.</span>
          <span>Contract Auditor LLM · CUAD fine-tuned</span>
        </footer>
      </main>
    </div>
  );
}
