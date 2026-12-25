export const DEFAULT_CHUNK_SIZE = 3500;
export const DEFAULT_CHUNK_OVERLAP = 300;

export function normalizeWhitespace(text: string): string {
  return text.split(/\s+/).filter(Boolean).join(" ");
}

export function chunkContract(
  text: string,
  maxChars = DEFAULT_CHUNK_SIZE,
  overlap = DEFAULT_CHUNK_OVERLAP,
): string[] {
  if (!Number.isInteger(maxChars) || maxChars <= 0) {
    throw new Error("maxChars must be a positive integer.");
  }
  if (!Number.isInteger(overlap) || overlap < 0 || overlap >= maxChars) {
    throw new Error("overlap must be an integer from zero up to maxChars - 1.");
  }

  const normalized = normalizeWhitespace(text);
  if (!normalized) return [];

  const chunks: string[] = [];
  let start = 0;
  while (start < normalized.length) {
    const hardEnd = Math.min(start + maxChars, normalized.length);
    let end = hardEnd;

    if (hardEnd < normalized.length) {
      const minimumBoundary = start + Math.floor(maxChars / 2);
      const sentenceEnds = [". ", "? ", "! ", "; "]
        .map((marker) => normalized.lastIndexOf(marker, hardEnd - 1))
        .filter((index) => index >= start);
      const sentenceEnd = sentenceEnds.length ? Math.max(...sentenceEnds) : -1;

      if (sentenceEnd >= minimumBoundary) {
        end = sentenceEnd + 1;
      } else {
        const wordEnd = normalized.lastIndexOf(" ", hardEnd - 1);
        if (wordEnd > start) end = wordEnd;
      }
    }

    const chunk = normalized.slice(start, end).trim();
    if (chunk) chunks.push(chunk);
    if (end >= normalized.length) break;

    const effectiveOverlap = Math.min(overlap, end - start - 1);
    start = Math.max(start + 1, end - effectiveOverlap);
    while (start < normalized.length && /\s/.test(normalized[start])) start += 1;
  }

  return chunks;
}
