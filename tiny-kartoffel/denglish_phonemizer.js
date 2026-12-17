import {Phonemizer} from './denglish/dizione/engine.js';
import {Model} from './denglish/dizione/g2p.js';
import * as dizioneTables from './denglish/dizione/tables.js';
import {VOWEL_SET} from './phonemizer.js';

export const EN_TO_DE = {
  p: [['p']], b: [['b']], t: [['t']], d: [['d']], k: [['k']], 'ɡ': [['ɡ']],
  f: [['f']], v: [['v']], θ: [['s']], ð: [['z']], s: [['s']], z: [['z']],
  'ʃ': [['ʃ']], 'ʒ': [['ʒ']], h: [['h']], m: [['m']], n: [['n']], ŋ: [['ŋ']],
  l: [['l']], 'ɹ': [['ʁ']], j: [['j']], w: [['w']], 'tʃ': [['tʃ']], 'dʒ': [['dʒ']],
  'ɾ': [['t']], 'ʔ': [],
  'ə': [['ə']], 'ɐ': [['ɐ']], 'ɚ': [['ɐ']], 'ᵻ': [['ɪ']], 'ɪ': [['ɪ']], i: [['i']],
  'iː': [['iː']], 'ɛ': [['ɛ']], 'æ': [['ɛ']], 'ʌ': [['a']], 'ɑː': [['aː']],
  'ɔ': [['ɔ']], 'ɔː': [['oː']], 'ʊ': [['ʊ']], 'uː': [['uː']], 'ɜː': [['øː']],
  'eɪ': [['eː']], 'aɪ': [['aɪ']], 'ɔɪ': [['ɔɪ']], 'oʊ': [['oː']], 'aʊ': [['aʊ']],
  'iə': [['iː']], 'oː': [['oː']],
  'ɑːɹ': [['aː'], ['ʁ']], 'ɔːɹ': [['oː'], ['ʁ']], 'oːɹ': [['oː'], ['ʁ']],
  'ɪɹ': [['ɪ'], ['ʁ']], 'ɛɹ': [['ɛ'], ['ʁ']], 'ʊɹ': [['ʊ'], ['ʁ']],
  'aɪɚ': [['aɪ'], ['ɐ']], 'aɪə': [['aɪ'], ['ə']], 'əl': [['ə'], ['l']], 'n̩': [['ə'], ['n']],
};

function mapPhone(phone, stress) {
  const mapped = EN_TO_DE[phone];
  if (!mapped) throw new Error(`Kein Mapping für englisches Phone ${phone}`);
  let placed = false;
  const out = [];
  for (const [germanPhone] of mapped) {
    const vowel = VOWEL_SET.has(germanPhone);
    out.push([germanPhone, !placed && vowel ? stress : 0]);
    if (vowel) placed = true;
  }
  return out;
}

function mapWord(word) {
  return word.flatMap(([phone, stress]) => mapPhone(phone, stress));
}

function mapPieces(pieces) {
  return pieces.map(piece => {
    if (piece[0]) return piece;
    return [false, piece[1].map(mapWord).filter(word => word.length)];
  });
}

async function fetchJson(url) {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`${url}: HTTP ${response.status}`);
  return response.json();
}

async function fetchDecompressed(url) {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`${url}: HTTP ${response.status}`);
  const stream = response.body.pipeThrough(new DecompressionStream('gzip'));
  return new Uint8Array(await new Response(stream).arrayBuffer());
}

function parseG2PTensors(manifest, bytes) {
  const all = new Float32Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 4);
  const out = {};
  for (const [name, info] of Object.entries(manifest.tensors)) {
    out[name] = {shape: info.shape, data: all.slice(info.offset, info.offset + info.size)};
  }
  return out;
}

function parseLexicon(bytes) {
  const text = new TextDecoder().decode(bytes);
  const lexicon = new Map();
  for (const line of text.split('\n')) {
    if (!line) continue;
    const tab = line.indexOf('\t');
    if (tab > 0) lexicon.set(line.slice(0, tab), line.slice(tab + 1));
  }
  return lexicon;
}

export class EnglishAccentPhonemizer {
  constructor(phonemizer) {
    this.phonemizer = phonemizer;
  }
  pieces(text) {
    return mapPieces(this.phonemizer.pieces(text));
  }
}

export async function loadEnglishAccentPhonemizer(base = './denglish_data/') {
  const [lexiconBytes, g2pBytes, tablesJson, g2pManifest, align, homographs] = await Promise.all([
    fetchDecompressed(base + 'lexicon.tsv.gz'),
    fetchDecompressed(base + 'g2p.bin.gz'),
    fetchJson(base + 'tables.json'),
    fetchJson(base + 'g2p_manifest.json'),
    fetchJson(base + 'align.json'),
    fetchJson(base + 'homographs.json'),
  ]);
  for (const [name, text] of Object.entries(tablesJson)) dizioneTables.DATA[name] = text;
  const tensors = parseG2PTensors(g2pManifest, g2pBytes);
  const tensor = name => {
    const info = g2pManifest.tensors[name];
    if (!info) throw new Error(`G2P-Tensor ${name} fehlt`);
    return tensors[name];
  };
  const model = new Model(g2pManifest.settings, tensor);
  const inner = new Phonemizer({
    lexicon: parseLexicon(lexiconBytes),
    align,
    model,
    homographs,
  });
  return new EnglishAccentPhonemizer(inner);
}
