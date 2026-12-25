"use client";

import { Fragment, useMemo, useState } from "react";
import { chunkContract } from "@/lib/chunking";
import { AUDIT_SAMPLES } from "@/lib/samples";
import type { AuditResponse, RiskLevel } from "@/lib/types";

type ResultTab = "findings" | "highlighted" | "json";

const riskStyles: Record<RiskLevel, string> = {
  low: "border-emerald-500/25 bg-emerald-500/10 text-emerald-300",
  medium: "border-amber-500/25 bg-amber-500/10 text-amber-300",
  high: "border-orange-500/25 bg-orange-500/10 text-orange-300",
  critical: "border-red-500/25 bg-red-500/10 text-red-300",
};

const riskLabels: Record<RiskLevel, string> = {
  low: "Low",
  medium: "Medium",
  high: "High",
  critical: "Critical",
};

const benchmarkRows = [
  {
    name: "Base Qwen2.5-7B-Instruct",
    json: "0.0%",
    f1: "0.0",
    risk: "0.0%",
    p95: "37,862.1 ms",
    tone: "text-zinc-400",
  },
  {
    name: "Qwen2.5-7B SFT (QLoRA)",
    json: "99.15%",
    f1: "0.8194",
    risk: "68.64%",
    p95: "31,923.0 ms",
    tone: "text-emerald-300",
  },
  {
    name: "Qwen2.5-7B SFT + DPO",
    json: "99.15%",
    f1: "0.7407",
    risk: "61.02%",
    p95: "30,389.9 ms",
    tone: "text-amber-300",
  },
];

function getHighlightedSegments(text: string, audit: AuditResponse["audit"]) {
  if (!audit) return [{ text, risk: null as RiskLevel | null }];

  const matches: { start: number; end: number; risk: RiskLevel }[] = [];
  for (const clause of audit.clauses) {
    if (!clause.exact_quote) continue;
    let fromIndex = 0;
    while (fromIndex < text.length) {
      const start = text.indexOf(clause.exact_quote, fromIndex);
      if (start < 0) break;
      matches.push({ start, end: start + clause.exact_quote.length, risk: clause.risk_level });
      fromIndex = start + clause.exact_quote.length;
    }
  }

  matches.sort((a, b) => a.start - b.start || b.end - a.end);
  const segments: { text: string; risk: RiskLevel | null }[] = [];
  let cursor = 0;
  for (const match of matches) {
    if (match.start < cursor) continue;
    if (match.start > cursor) segments.push({ text: text.slice(cursor, match.start), risk: null });
    segments.push({ text: text.slice(match.start, match.end), risk: match.risk });
    cursor = match.end;
  }
  if (cursor < text.length) segments.push({ text: text.slice(cursor), risk: null });
  return segments;
}

export default function Home() {
  const [chunks, setChunks] = useState<string[]>(() => chunkContract(AUDIT_SAMPLES[0].text));
  const [selectedChunk, setSelectedChunk] = useState(0);
  const [selectedSample, setSelectedSample] = useState<string | null>(null);
  const [result, setResult] = useState<AuditResponse | null>(null);
  const [activeTab, setActiveTab] = useState<ResultTab>("findings");
  const [loading, setLoading] = useState(false);
  const [copyLabel, setCopyLabel] = useState("Copy JSON");
  const [fileError, setFileError] = useState<string | null>(null);

  const activeText = chunks[selectedChunk] ?? "";
  const audit = result?.audit ?? null;
  const highlightedSegments = useMemo(
    () => getHighlightedSegments(activeText, audit),
    [activeText, audit],
  );
  const rawJson = result?.raw_output ?? (audit ? JSON.stringify(audit, null, 2) : "");

  function updateActiveText(value: string) {
    setSelectedSample(null);
    if (value.length > 3500) {
      const updatedChunks = chunkContract(value);
      setChunks((current) => [
        ...current.slice(0, selectedChunk),
        ...updatedChunks,
        ...current.slice(selectedChunk + 1),
      ]);
      setSelectedChunk(selectedChunk + updatedChunks.length - 1);
      return;
    }
    setChunks((current) =>
      current.map((chunk, index) => (index === selectedChunk ? value : chunk)),
    );
  }

  async function handleFileUpload(file?: File) {
    if (!file) return;
    setFileError(null);
    if (!file.name.toLowerCase().endsWith(".txt") && file.type !== "text/plain") {
      setFileError("Choose a plain-text .txt file.");
      return;
    }
    const text = await file.text();
    const nextChunks = chunkContract(text);
    if (!nextChunks.length) {
      setFileError("The selected file is empty.");
      return;
    }
    setChunks(nextChunks);
    setSelectedChunk(0);
    setSelectedSample(null);
    setResult(null);
  }

  function selectSample(sampleId: string) {
    const sample = AUDIT_SAMPLES.find((item) => item.id === sampleId);
    if (!sample) return;
    setSelectedSample(sample.id);
    setChunks(chunkContract(sample.text));
    setSelectedChunk(0);
    setResult(null);
    setActiveTab("findings");
    setFileError(null);
  }

  function loadInstantResult() {
    const sample =
      AUDIT_SAMPLES.find((item) => item.id === selectedSample) ?? AUDIT_SAMPLES[0];
    setSelectedSample(sample.id);
    setChunks(chunkContract(sample.text));
    setSelectedChunk(0);
    setResult(sample.result);
    setActiveTab("findings");
    setFileError(null);
  }

  async function auditLive() {
    if (!activeText.trim()) {
      setResult({
        valid: false,
        latency_ms: 0,
        error: "Enter contract text before starting an audit.",
        audit: null,
        raw_output: null,
      });
      return;
    }

    setLoading(true);
    setResult(null);
    setActiveTab("findings");
    const started = performance.now();
    try {
      const response = await fetch("/api/audit", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text: activeText }),
      });
      const payload = (await response.json()) as AuditResponse;
      setResult({
        ...payload,
        latency_ms:
          typeof payload.latency_ms === "number"
            ? payload.latency_ms
            : Math.round(performance.now() - started),
      });
    } catch {
      setResult({
        valid: false,
        latency_ms: Math.round(performance.now() - started),
        error: "Unable to reach the audit API. Check your connection and try again.",
        audit: null,
        raw_output: null,
      });
    } finally {
      setLoading(false);
    }
  }

  async function copyRawJson() {
    if (!rawJson) return;
    await navigator.clipboard.writeText(rawJson);
    setCopyLabel("Copied");
    window.setTimeout(() => setCopyLabel("Copy JSON"), 1400);
  }

  return (
    <main className="min-h-screen px-4 pb-8 pt-5 sm:px-7 lg:px-10">
      <div className="mx-auto max-w-[1440px]">
        <header className="flex flex-col justify-between gap-5 border-b border-zinc-800/80 pb-5 sm:flex-row sm:items-center">
          <div className="flex items-center gap-3">
            <div className="flex size-10 items-center justify-center rounded-xl border border-emerald-500/20 bg-emerald-500/10 text-emerald-300">
              <svg viewBox="0 0 24 24" fill="none" className="size-5" aria-hidden="true">
                <path d="M12 3 19 6v5c0 4.7-3 8-7 10-4-2-7-5.3-7-10V6l7-3Z" stroke="currentColor" strokeWidth="1.5" />
                <path d="m9 12 2 2 4-4" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round" />
              </svg>
            </div>
            <div>
              <h1 className="text-[17px] font-semibold tracking-tight text-zinc-100">
                Contract Auditor <span className="text-zinc-500">LLM</span>
              </h1>
              <p className="mt-0.5 text-xs text-zinc-500">Schema-grounded clause review</p>
            </div>
          </div>
          <nav aria-label="Project links" className="flex flex-wrap gap-2">
            <a className="link-badge" href="https://github.com/alihaider1001/contract-auditor-llm-ft" target="_blank" rel="noreferrer">GitHub <span aria-hidden="true">↗</span></a>
            <a className="link-badge" href="https://huggingface.co/ali1001/contract-auditor-qwen2.5-7b-sft" target="_blank" rel="noreferrer">HF Model <span aria-hidden="true">↗</span></a>
            <a className="link-badge border-emerald-900/70 text-emerald-300 hover:border-emerald-700" href="https://huggingface.co/spaces/ali1001/contract-auditor-api" target="_blank" rel="noreferrer"><span className="mr-1.5 inline-block size-1.5 rounded-full bg-emerald-400" />Live Space <span aria-hidden="true">↗</span></a>
          </nav>
        </header>

        <section aria-label="Held-out benchmark metrics" className="mt-5 grid overflow-hidden rounded-xl border border-zinc-800/80 bg-zinc-950/70 sm:grid-cols-3">
          {benchmarkRows.map((row, index) => (
            <div key={row.name} className={`px-4 py-3.5 ${index ? "border-t border-zinc-800/80 sm:border-l sm:border-t-0" : ""}`}>
              <div className="flex items-start justify-between gap-2">
                <p className={`text-xs font-medium ${row.tone}`}>{row.name}</p>
                {index === 1 && <span className="shrink-0 rounded border border-emerald-500/20 bg-emerald-500/10 px-1.5 py-0.5 text-[9px] font-semibold uppercase tracking-wide text-emerald-300">Live · recommended</span>}
                {index === 2 && <span className="shrink-0 rounded border border-zinc-700 px-1.5 py-0.5 text-[9px] font-medium uppercase tracking-wide text-zinc-500">Ablation</span>}
              </div>
              <div className="mt-2 grid grid-cols-4 gap-2">
                {[
                  ["JSON", row.json],
                  ["F1", row.f1],
                  ["Risk", row.risk],
                  ["p95", row.p95],
                ].map(([label, value]) => (
                  <div key={label}>
                    <p className="text-[9px] uppercase tracking-[0.12em] text-zinc-600">{label}</p>
                    <p className="mt-0.5 whitespace-nowrap text-[11px] font-medium tabular-nums text-zinc-300">{value}</p>
                  </div>
                ))}
              </div>
            </div>
          ))}
        </section>
        <p className="mt-2 text-right text-[10px] tracking-wide text-zinc-600">CUAD held-out · n=118 · strict JSON, no fence stripping</p>

        <section className="mt-5 grid items-start gap-4 lg:grid-cols-[minmax(0,0.92fr)_minmax(0,1.08fr)]">
          <div className="panel overflow-hidden">
            <div className="flex items-center justify-between border-b border-zinc-800/80 px-4 py-3">
              <div>
                <h2 className="text-sm font-semibold text-zinc-200">Contract excerpt</h2>
                <p className="mt-0.5 text-[11px] text-zinc-500">Review a clause or upload a text file</p>
              </div>
              <label className="cursor-pointer rounded-lg border border-zinc-700/80 bg-zinc-900 px-3 py-2 text-[11px] font-medium text-zinc-300 transition hover:border-zinc-500 hover:text-white">
                Upload .txt
                <input
                  type="file"
                  accept=".txt,text/plain"
                  className="sr-only"
                  onChange={(event) => void handleFileUpload(event.target.files?.[0])}
                />
              </label>
            </div>

            <div className="space-y-4 p-4">
              <div>
                <p className="mb-2 text-[10px] font-semibold uppercase tracking-[0.14em] text-zinc-600">Instant examples</p>
                <div className="flex flex-wrap gap-2">
                  {AUDIT_SAMPLES.map((sample) => (
                    <button
                      key={sample.id}
                      type="button"
                      onClick={() => selectSample(sample.id)}
                      className={`rounded-lg border px-3 py-2 text-[11px] transition ${
                        selectedSample === sample.id
                          ? "border-zinc-600 bg-zinc-800 text-zinc-100"
                          : "border-zinc-800 bg-zinc-950 text-zinc-400 hover:border-zinc-700 hover:text-zinc-200"
                      }`}
                    >
                      {sample.label}
                      <span className="ml-1.5 text-zinc-600">{sample.region}</span>
                    </button>
                  ))}
                </div>
              </div>

              <div className="flex items-center justify-between">
                <label htmlFor="contract-text" className="text-[10px] font-semibold uppercase tracking-[0.14em] text-zinc-600">Editable text</label>
                <label className="flex items-center gap-2 text-[11px] text-zinc-500">
                  Chunk
                  <select
                    value={selectedChunk}
                    onChange={(event) => setSelectedChunk(Number(event.target.value))}
                    className="rounded-md border border-zinc-800 bg-zinc-950 px-2 py-1.5 text-zinc-300 outline-none focus:border-zinc-600"
                    aria-label="Select contract chunk"
                  >
                    {chunks.map((_, index) => (
                      <option key={index} value={index}>{index + 1} / {chunks.length}</option>
                    ))}
                  </select>
                </label>
              </div>
              <textarea
                id="contract-text"
                value={activeText}
                onChange={(event) => updateActiveText(event.target.value)}
                placeholder="Paste a contract excerpt here, or upload a .txt file..."
                className="scrollbar-thin min-h-[310px] w-full resize-y rounded-xl border border-zinc-800 bg-zinc-950/80 p-4 font-mono text-[12px] leading-6 text-zinc-300 outline-none transition placeholder:text-zinc-700 focus:border-zinc-600"
                spellCheck={false}
              />
              <div className="flex items-center justify-between text-[10px] text-zinc-600">
                <span>{activeText.length.toLocaleString()} characters · chunks at 3,500 with 300 overlap</span>
                <span className={activeText.length > 5000 ? "text-amber-400" : ""}>API limit 5,000</span>
              </div>
              {fileError && <p role="alert" className="text-xs text-red-300">{fileError}</p>}

              <div className="grid gap-2 sm:grid-cols-2">
                <button
                  type="button"
                  onClick={() => void auditLive()}
                  disabled={loading || !activeText.trim()}
                  className="flex items-center justify-center gap-2 rounded-lg bg-emerald-400 px-4 py-3 text-xs font-semibold text-zinc-950 transition hover:bg-emerald-300 disabled:cursor-not-allowed disabled:opacity-50"
                >
                  {loading ? <span className="size-3 animate-spin rounded-full border-2 border-zinc-950/30 border-t-zinc-950" /> : <span aria-hidden="true">↗</span>}
                  {loading ? "Waking ZeroGPU…" : "Audit Live (ZeroGPU)"}
                </button>
                <button
                  type="button"
                  onClick={loadInstantResult}
                  className="rounded-lg border border-zinc-700/80 bg-zinc-900 px-4 py-3 text-xs font-medium text-zinc-300 transition hover:border-zinc-500 hover:bg-zinc-800"
                >
                  Load Instant Sample Result
                </button>
              </div>
              <p className="text-center text-[10px] text-zinc-600">Live inference may take a moment while the Space starts.</p>
            </div>
          </div>

          <div className="panel min-h-[540px] overflow-hidden">
            <div className="flex flex-wrap items-center justify-between gap-3 border-b border-zinc-800/80 px-4 py-3">
              <div className="flex items-center gap-2">
                {result ? (
                  <span className={`rounded-full border px-2.5 py-1 text-[10px] font-semibold ${
                    result.valid
                      ? "border-emerald-500/25 bg-emerald-500/10 text-emerald-300"
                      : "border-red-500/25 bg-red-500/10 text-red-300"
                  }`}>
                    <span className={`mr-1.5 inline-block size-1.5 rounded-full ${result.valid ? "bg-emerald-400" : "bg-red-400"}`} />
                    {result.valid ? "Valid JSON" : "Invalid JSON"}
                  </span>
                ) : (
                  <span className="rounded-full border border-zinc-800 bg-zinc-900 px-2.5 py-1 text-[10px] text-zinc-500">Awaiting audit</span>
                )}
                <span className="text-[11px] tabular-nums text-zinc-500">{result ? `${result.latency_ms.toFixed(1)} ms` : "— ms"}</span>
              </div>
              <div className="flex flex-wrap items-center gap-2">
                {audit?.jurisdiction && <span className="rounded-full border border-sky-500/20 bg-sky-500/10 px-2.5 py-1 text-[10px] text-sky-300">{audit.jurisdiction}</span>}
                {audit && (
                  <>
                    <span className={`rounded-full border px-2.5 py-1 text-[10px] font-semibold ${riskStyles[audit.overall_risk]}`}>
                      {riskLabels[audit.overall_risk]} risk
                    </span>
                    {audit.requires_legal_counsel && <span className="rounded-full border border-red-500/20 bg-red-500/10 px-2.5 py-1 text-[10px] text-red-300">Counsel review</span>}
                  </>
                )}
              </div>
            </div>

            <div className="flex items-center justify-between border-b border-zinc-800/80 px-4">
              <div className="flex gap-5" role="tablist" aria-label="Audit result views">
                {([
                  ["findings", "Findings"],
                  ["highlighted", "Highlighted Text"],
                  ["json", "Raw JSON"],
                ] as const).map(([tab, label]) => (
                  <button
                    key={tab}
                    type="button"
                    role="tab"
                    aria-selected={activeTab === tab}
                    onClick={() => setActiveTab(tab)}
                    className={`border-b-2 py-3 text-[11px] transition ${
                      activeTab === tab
                        ? "border-emerald-400 text-zinc-100"
                        : "border-transparent text-zinc-500 hover:text-zinc-300"
                    }`}
                  >
                    {label}
                  </button>
                ))}
              </div>
              {activeTab === "json" && (
                <button type="button" onClick={() => void copyRawJson()} disabled={!rawJson} className="text-[10px] text-zinc-500 hover:text-zinc-200 disabled:opacity-40">{copyLabel}</button>
              )}
            </div>

            <div className="scrollbar-thin max-h-[690px] min-h-[410px] overflow-y-auto p-4">
              {loading ? (
                <div className="flex min-h-[370px] flex-col items-center justify-center text-center">
                  <span className="size-7 animate-spin rounded-full border-2 border-zinc-700 border-t-emerald-400" />
                  <p className="mt-4 text-sm text-zinc-300">Connecting to the live Space</p>
                  <p className="mt-1 text-xs text-zinc-600">ZeroGPU may need a short cold start.</p>
                </div>
              ) : !result ? (
                <div className="flex min-h-[370px] flex-col items-center justify-center text-center">
                  <div className="mb-3 flex size-11 items-center justify-center rounded-xl border border-zinc-800 bg-zinc-900 text-zinc-500">§</div>
                  <p className="text-sm font-medium text-zinc-300">Audit results appear here</p>
                  <p className="mt-1 max-w-xs text-xs leading-5 text-zinc-600">Run the live model or load a pre-computed sample result to explore the interface.</p>
                </div>
              ) : result.error && !result.audit && activeTab === "findings" ? (
                <div className="rounded-xl border border-red-500/20 bg-red-500/[0.04] p-4">
                  <p className="text-xs font-semibold text-red-300">Audit unavailable</p>
                  <p className="mt-2 text-xs leading-5 text-zinc-400">{result.error}</p>
                </div>
              ) : activeTab === "findings" ? (
                <div className="space-y-3">
                  {audit?.clauses.length ? audit.clauses.map((clause, index) => (
                    <article key={`${clause.category}-${index}`} className="rounded-xl border border-zinc-800 bg-zinc-950/70 p-4">
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <div className="flex items-center gap-2">
                          <span className="font-mono text-[10px] text-zinc-600">{String(index + 1).padStart(2, "0")}</span>
                          <h3 className="text-xs font-semibold text-zinc-200">{clause.category.replaceAll("_", " ")}</h3>
                        </div>
                        <span className={`rounded-full border px-2 py-0.5 text-[9px] font-medium ${riskStyles[clause.risk_level]}`}>{riskLabels[clause.risk_level]}</span>
                      </div>
                      <p className="mt-3 text-xs leading-5 text-zinc-400">{clause.summary}</p>
                      <div className="mt-3 rounded-lg border-l-2 border-zinc-700 bg-zinc-900/70 px-3 py-2">
                        <p className="text-[9px] font-semibold uppercase tracking-[0.12em] text-zinc-600">Recommended action</p>
                        <p className="mt-1 text-[11px] leading-5 text-zinc-300">{clause.recommended_action}</p>
                      </div>
                      <button type="button" onClick={() => setActiveTab("highlighted")} className="mt-3 text-left text-[10px] leading-5 text-zinc-500 transition hover:text-emerald-300">
                        <span className="mr-1 text-zinc-700">Quote</span>“{clause.exact_quote}”
                      </button>
                    </article>
                  )) : (
                    <p className="rounded-xl border border-zinc-800 bg-zinc-950/60 p-4 text-xs text-zinc-500">No clause findings were returned for this excerpt.</p>
                  )}
                  {audit && audit.missing_protections.length > 0 && (
                    <div className="rounded-xl border border-zinc-800 bg-zinc-950/60 p-4">
                      <h3 className="text-[10px] font-semibold uppercase tracking-[0.12em] text-zinc-500">Missing protections</h3>
                      <div className="mt-2 flex flex-wrap gap-1.5">
                        {audit.missing_protections.map((item) => <span key={item} className="rounded-md border border-zinc-800 px-2 py-1 text-[10px] text-zinc-500">{item.replaceAll("_", " ")}</span>)}
                      </div>
                    </div>
                  )}
                </div>
              ) : activeTab === "highlighted" ? (
                <div className="rounded-xl border border-zinc-800 bg-zinc-950/70 p-4">
                  <p className="mb-4 text-[10px] uppercase tracking-[0.12em] text-zinc-600">Verbatim clause matches · risk-colored</p>
                  <p className="whitespace-pre-wrap break-words font-mono text-[12px] leading-7 text-zinc-400">
                    {highlightedSegments.map((segment, index) => (
                      segment.risk ? (
                        <mark key={index} className={`rounded px-0.5 text-zinc-100 ${`risk-highlight-${segment.risk}`}`}>{segment.text}</mark>
                      ) : <Fragment key={index}>{segment.text}</Fragment>
                    ))}
                  </p>
                </div>
              ) : (
                <pre className="scrollbar-thin overflow-x-auto rounded-xl border border-zinc-800 bg-zinc-950/80 p-4 font-mono text-[11px] leading-5 text-emerald-200/80">
                  {rawJson || "{}"}
                </pre>
              )}
            </div>
          </div>
        </section>

        <footer className="mt-7 flex flex-col items-center justify-between gap-2 border-t border-zinc-800/70 pt-4 text-[10px] text-zinc-600 sm:flex-row">
          <p>Portfolio demo for informational purposes only — not legal advice.</p>
          <p>CUAD held-out evaluation · n=118 · strict JSON schema</p>
        </footer>
      </div>
    </main>
  );
}
