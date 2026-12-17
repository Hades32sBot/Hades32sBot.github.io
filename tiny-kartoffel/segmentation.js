/* Sentence/chunk segmentation over the phonemizer's normalized piece stream. */

export const MAX_INPUT_BYTES = 4096;
export const DEFAULT_CHUNK_TOKENS = 200;

const TERMINAL_PUNCT = new Set(['.', '?', '!', '…']);
const CLOSING_PUNCT = new Set(['"', "'", ')']);
const BREAK_PUNCT = new Set([',', ';', ':', '—', '.', '?', '!', '…']);

export function flattenPieces(pieces) {
  const units = [];
  for (const [isPunctuation, value] of pieces) {
    if (isPunctuation) {
      units.push({type:'punct', value});
    } else {
      for (const phones of value) units.push({type:'word', phones});
    }
  }
  return units;
}

export function unitsToPieces(units) {
  const pieces = [];
  let words = [];
  const flush = () => {
    if (words.length) pieces.push([false, words]);
    words = [];
  };
  for (const unit of units) {
    if (unit.type === 'word') words.push(unit.phones);
    else {
      flush();
      pieces.push([true, unit.value]);
    }
  }
  flush();
  return pieces;
}

export function estimateUnitsTokenCount(units) {
  // Mirrors tokenizePieces(): BOS/EOS, one phone per unit phone, SP only between
  // directly adjacent spoken words, and no duplicate consecutive punctuation.
  let count = 2;
  let lastWasPhone = false;
  let lastPunctuation = null;
  for (const unit of units) {
    if (unit.type === 'word') {
      if (lastWasPhone) count += 1;
      count += unit.phones.length;
      lastWasPhone = true;
      lastPunctuation = null;
    } else {
      if (lastPunctuation !== unit.value) count += 1;
      lastWasPhone = false;
      lastPunctuation = unit.value;
    }
  }
  return count;
}

function hasSpeech(units) {
  return units.some(unit => unit.type === 'word' && unit.phones.length);
}

export function splitPiecesIntoSentences(pieces) {
  const sentences = [];
  let current = [];
  let terminalSeen = false;
  const items = [...pieces];
  for (let i = 0; i < items.length; i++) {
    const piece = items[i];
    current.push(piece);
    const [isPunctuation, value] = piece;
    if (isPunctuation && TERMINAL_PUNCT.has(value)) terminalSeen = true;
    if (!terminalSeen) continue;

    // Keep repeated terminal punctuation and closing quotes/parentheses attached
    // to the sentence they belong to instead of starting a punctuation-only chunk.
    const next = items[i + 1];
    if (next?.[0] && (TERMINAL_PUNCT.has(next[1]) || CLOSING_PUNCT.has(next[1]))) continue;
    sentences.push(current);
    current = [];
    terminalSeen = false;
  }
  if (current.length) sentences.push(current);
  return sentences;
}

function copyRangeCount(units, start, endExclusive) {
  return estimateUnitsTokenCount(units.slice(start, endExclusive));
}

export function splitLongUnits(units, maxTokens = DEFAULT_CHUNK_TOKENS) {
  if (estimateUnitsTokenCount(units) <= maxTokens) return [units];
  const chunks = [];
  let start = 0;
  while (start < units.length) {
    let end = start;
    let lastPreferredBreak = -1;
    while (end < units.length) {
      const nextCount = copyRangeCount(units, start, end + 1);
      if (nextCount > maxTokens && end > start) break;
      if (units[end].type === 'punct' && BREAK_PUNCT.has(units[end].value)) {
        // Do not split immediately after a tiny fragment merely because it has punctuation.
        if (end + 1 - start >= 8) lastPreferredBreak = end + 1;
      }
      end++;
      if (nextCount > maxTokens) break;
    }

    let split = end;
    if (end < units.length && lastPreferredBreak > start) split = lastPreferredBreak;
    if (split <= start) split = Math.min(start + 1, units.length);
    chunks.push(units.slice(start, split));
    start = split;
  }
  return chunks.filter(hasSpeech);
}

export function buildSpeechChunks(pieces, maxTokens = DEFAULT_CHUNK_TOKENS) {
  const chunks = [];
  let current = [];
  let carryPunctuation = [];
  const flush = () => {
    if (hasSpeech(current)) chunks.push(unitsToPieces(current));
    current = [];
  };
  for (const sentencePieces of splitPiecesIntoSentences(pieces)) {
    const units = flattenPieces([...carryPunctuation, ...sentencePieces]);
    carryPunctuation = [];
    if (!hasSpeech(units)) {
      carryPunctuation = units;
      continue;
    }
    for (const part of splitLongUnits(units, maxTokens)) {
      if (!hasSpeech(part)) continue;
      // Pack short sentences together, but only at sentence boundaries. Oversized
      // sentences have already been subdivided by splitLongUnits().
      if (current.length && estimateUnitsTokenCount([...current, ...part]) > maxTokens) flush();
      current.push(...part);
      if (estimateUnitsTokenCount(current) >= maxTokens) flush();
    }
  }
  flush();
  return chunks;
}

export function utf8Bytes(text) {
  return new TextEncoder().encode(text).length;
}
