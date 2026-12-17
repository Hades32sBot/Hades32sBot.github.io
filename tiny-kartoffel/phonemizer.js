/* Browser port of the bundled German dizione frontend (pure JS, no backend). */

export const PAD = '<pad>', BOS = '<bos>', EOS = '<eos>', SP = '<sp>', UNK = '<unk>';
export const SPECIALS = [PAD, BOS, EOS, SP, UNK];
export const PUNCTUATION = [',', '.', '?', '!', ';', ':', '"', "'", '(', ')', '—', '…'];
export const CONSONANTS = [
  'p','b','t','d','k','ɡ','f','v','s','z','ʃ','ʒ','ç','x','h','pf','ts','tʃ','dʒ','m','n','ŋ','l','ʁ','j','w'
];
export const VOWELS = [
  'a','ɛ','ɪ','ɔ','ʊ','ʏ','œ','aː','eː','ɛː','iː','oː','uː','yː','øː','e','i','o','u','y','ø','ə','ɐ','aɪ','aʊ','ɔɪ','ɑ̃','ɛ̃','ɔ̃','œ̃'
];
export const PHONES = [...CONSONANTS, ...VOWELS];
export const SYMBOLS = [...SPECIALS, ...PUNCTUATION, ...PHONES];
export const SYMBOL_TO_ID = Object.fromEntries(SYMBOLS.map((s, i) => [s, i]));
export const PHONE_SET = new Set(PHONES);
export const VOWEL_SET = new Set(VOWELS);
const PUNCT_SET = new Set(PUNCTUATION);

const LETTER_RE = /\p{L}/u;
const UPPER_RE = /\p{Lu}/u;

function isAlpha(ch) { return LETTER_RE.test(ch); }
function isDigit(ch) { return ch >= '0' && ch <= '9'; }
function isAlnum(ch) { return LETTER_RE.test(ch) || isDigit(ch); }
function tupleP(...phones) { return phones.map(p => [p, 0]); }
function clamp(x, a, b) { return Math.min(b, Math.max(a, x)); }

function combining(ch) {
  return /^\p{M}$/u.test(ch);
}

export function parseSpacedPhones(text) {
  const out = [];
  for (const unit of text.trim().split(/\s+/)) {
    if (!unit) continue;
    const stress = unit[0] === 'ˈ' ? 1 : unit[0] === 'ˌ' ? 2 : 0;
    const phone = stress ? unit.slice(1) : unit;
    if (!PHONE_SET.has(phone)) throw new Error(`unknown phone ${phone}`);
    out.push([phone, stress && VOWEL_SET.has(phone) ? stress : 0]);
  }
  return out;
}

export function settleStress(phones) {
  const out = phones.map(([ph, st]) => [ph, VOWEL_SET.has(ph) ? st : 0]);
  const prim = out.map(([, st], i) => st === 1 ? i : -1).filter(i => i >= 0);
  for (const idx of prim.slice(1)) out[idx][1] = 2;
  return out;
}

function phonesToKey(phones) { return phones.map(([p, s]) => `${s}:${p}`).join(' '); }

/* Binary-searchable immutable lexicon. The TSV is sorted by word, so keeping one
   large string plus line offsets avoids hundreds of megabytes of Map/object overhead. */
class Lexicon {
  constructor(text) {
    this.text = text;
    this.starts = new Uint32Array((text.match(/\n/g) || []).length + 1);
    let n = 0;
    this.starts[n++] = 0;
    for (let i = 0; i < text.length; i++) if (text.charCodeAt(i) === 10 && i + 1 < text.length) this.starts[n++] = i + 1;
    this.count = n;
    this.cache = new Map();
  }
  lineBounds(index) {
    const start = this.starts[index];
    let end = this.text.indexOf('\n', start);
    if (end < 0) end = this.text.length;
    return [start, end];
  }
  lookup(word) {
    if (this.cache.has(word)) return this.cache.get(word);
    let lo = 0, hi = this.count - 1, found = null;
    while (lo <= hi) {
      const mid = (lo + hi) >> 1;
      const [start, end] = this.lineBounds(mid);
      const tab = this.text.indexOf('\t', start);
      const key = this.text.slice(start, tab);
      if (key === word) {
        found = parseSpacedPhones(this.text.slice(tab + 1, end));
        break;
      }
      if (key < word) lo = mid + 1; else hi = mid - 1;
    }
    // Bound the cache: infrequent compound lookup misses should not grow forever.
    if (this.cache.size < 20000) this.cache.set(word, found);
    return found;
  }
}

/* ------------------------- German text normalization ------------------------- */

const MONTHS = ['Januar','Februar','März','April','Mai','Juni','Juli','August','September','Oktober','November','Dezember'];
const MONTH_MAP = Object.fromEntries(MONTHS.map(m => [m.toLowerCase(), m]));
Object.assign(MONTH_MAP, {
  jan:'Januar', feb:'Februar', mär:'März', apr:'April', jun:'Juni', jul:'Juli', aug:'August', sep:'September',
  sept:'September', okt:'Oktober', nov:'November', dez:'Dezember'
});
const MONTH_RE = Object.keys(MONTH_MAP).sort((a,b)=>b.length-a.length).join('|');
const ONES = ['null','eins','zwei','drei','vier','fünf','sechs','sieben','acht','neun','zehn','elf','zwölf','dreizehn','vierzehn','fünfzehn','sechzehn','siebzehn','achtzehn','neunzehn'];
const TENS = ['','','zwanzig','dreißig','vierzig','fünfzig','sechzig','siebzig','achtzig','neunzig'];
const ORDINAL_IRREGULAR = {
  1:'erst',2:'zweit',3:'dritt',4:'viert',5:'fünft',6:'sechst',7:'siebt',8:'acht',9:'neunt',10:'zehnt',11:'elft',12:'zwölft',
  13:'dreizehnt',14:'vierzehnt',15:'fünfzehnt',16:'sechzehnt',17:'siebzehnt',18:'achtzehnt',19:'neunzehnt'
};
const DATIVE_PREP = new Set(['am','zum','vom','im','beim','seit','ab','den','dem','des','einem','einen','eines']);
const WEAK_ART = new Set(['der','die','das','eine','dieser','diese','dieses','jeder','jede','jedes','mein','meine','sein','seine','ihr','ihre']);
const MULTI_ABBR = [
  [/\bz\.\s*B\./giu, 'zum Beispiel'], [/\bd\.\s*h\./giu, 'das heißt'],
  [/\bu\.\s*a\./giu, 'unter anderem'], [/\bu\.\s*U\./giu, 'unter Umständen'],
  [/\bu\.\s*v\.\s*m\./giu, 'und vieles mehr'], [/\bi\.\s*d\.\s*R\./giu, 'in der Regel'],
  [/\bm\.\s*E\./giu, 'meines Erachtens'], [/\bo\.\s*ä\./giu, 'oder ähnlich'],
  [/\bv\.\s*Chr\./giu, 'vor Christus'], [/\bn\.\s*Chr\./giu, 'nach Christus'],
  [/\bChr\./giu, 'Christus'], [/\bCo\./giu, 'Co']
];
const CURRENCY = {
  '€':['Euro','Euro','Cent','Cent'], EUR:['Euro','Euro','Cent','Cent'],
  '$':['Dollar','Dollar','Cent','Cent'], USD:['Dollar','Dollar','Cent','Cent'],
  '£':['Pfund','Pfund','Pence','Pence'], GBP:['Pfund','Pfund','Pence','Pence'],
  CHF:['Schweizer Franken','Schweizer Franken','Rappen','Rappen'],
  '¥':['Yen','Yen','',''], JPY:['Yen','Yen','','']
};
const INITIALISMS = new Set(`ARD ZDF NDR WDR SWR MDR BR HR RBB SR ORF SRF SPD CDU CSU FDP AFD BSW EU USA UN UNO WHO EZB IWF BKA BND LKA BGH BGB STGB DSGVO GMBH AG KG OHG UG PKW LKW ICE DB ADAC TÜV DEKRA IHK DAX BIP MWST KI AI IT PC CPU GPU RAM SSD HDD USB HDMI PDF URL HTTP HTTPS HTML CSS API SDK CLI LLM NLP TTS ASR GPS SMS MMS PIN TAN IBAN BIC NFC QR LED LCD OLED TV HD UHD DVD CD LP DJ VIP FAQ DIY DNA RNA HIV CO2 H2O SCP RPG FPS NPC PVP CEO CTO CFO COO PR HR NRW DDR BRD NS SS SA RAF CIA FBI NSA NASA ESA`.split(' '));
const SYMBOL_WORDS = {
  '&':'und','+':'plus','=':'gleich','%':'Prozent','×':'mal','÷':'geteilt durch','±':'plus minus','©':'Copyright','§':'Paragraph','°':'Grad',
  '≥':'größer gleich','≤':'kleiner gleich','≠':'ungleich','≈':'ungefähr','∞':'unendlich','€':'Euro','$':'Dollar','£':'Pfund','@':'ät'
};
const QUOTE_MAP = {
  '‘':"'",'’':"'",'‚':"'",'‛':"'",'`':"'",'´':"'", '“':'"','”':'"','„':'"','‟':'"','«':'"','»':'"',
  '–':'—','―':'—','[':'(','{':'(',']':')','}':')','\u00a0':' ','\u202f':' ','\u2009':' ','\u00ad':''
};
const DE_WORD_RE = /[\p{L}]+(?:['-][\p{L}]+)*/uy;

function replaceMappedChars(text) {
  return [...text].map(ch => QUOTE_MAP[ch] ?? ch).join('');
}
function escapeRe(s) { return s.replace(/[.*+?^${}()|[\]\\]/g, '\\$&'); }
function cleanInt(s) { return parseInt(String(s).replaceAll('.', ''), 10); }

export function cardinal(n, feminine=false, beforeNoun=false) {
  if (n < 0) return 'minus ' + cardinal(-n, feminine, beforeNoun);
  if (n === 0) return 'null';
  if (n === 1) return feminine ? 'eine' : beforeNoun ? 'ein' : 'eins';
  if (n < 20) return ONES[n];
  if (n < 100) {
    const tens = Math.floor(n / 10), ones = n % 10;
    if (ones === 0) return TENS[tens];
    return `${ones === 1 ? 'ein' : ONES[ones]}und${TENS[tens]}`;
  }
  if (n < 1000) {
    const hundreds = Math.floor(n / 100), rem = n % 100;
    const head = hundreds === 1 ? 'einhundert' : `${ONES[hundreds]}hundert`;
    return rem === 0 ? head : head + cardinal(rem, feminine, beforeNoun);
  }
  if (n < 1_000_000) {
    const thousands = Math.floor(n / 1000), rem = n % 1000;
    const head = thousands === 1 ? 'eintausend' : `${cardinal(thousands, false, true)}tausend`;
    return rem === 0 ? head : head + cardinal(rem, feminine, beforeNoun);
  }
  if (n < 1_000_000_000) {
    const millions = Math.floor(n / 1_000_000), rem = n % 1_000_000;
    const head = millions === 1 ? 'eine Million' : `${cardinal(millions, false, true)} Millionen`;
    return rem === 0 ? head : `${head} ${cardinal(rem, feminine, beforeNoun)}`;
  }
  if (n < 1_000_000_000_000) {
    const billions = Math.floor(n / 1_000_000_000), rem = n % 1_000_000_000;
    const head = billions === 1 ? 'eine Milliarde' : `${cardinal(billions, false, true)} Milliarden`;
    return rem === 0 ? head : `${head} ${cardinal(rem, feminine, beforeNoun)}`;
  }
  return [...String(n)].map(d => ONES[+d]).join(' ');
}
function yearWords(n) {
  if (n >= 1100 && n <= 1999) {
    const century = Math.floor(n / 100), rem = n % 100;
    const head = `${cardinal(century)}hundert`;
    return rem === 0 ? head : head + cardinal(rem);
  }
  return cardinal(n);
}
function ordinalStem(n) {
  if (ORDINAL_IRREGULAR[n]) return ORDINAL_IRREGULAR[n];
  if (n >= 20 && n < 100) return cardinal(n) + 'st';
  if (n >= 100) {
    const rem = n % 100;
    if (rem === 0) return cardinal(n) + 'st';
    return cardinal(n - rem) + ordinalStem(rem);
  }
  return cardinal(n) + 't';
}
function ordinalWord(n, ending='e') { return ordinalStem(n) + ending; }
function decimalWords(intPart, fracPart) {
  const lead = cardinal(parseInt(intPart, 10));
  const tail = fracPart.length <= 2 && !fracPart.startsWith('0')
    ? cardinal(parseInt(fracPart, 10))
    : [...fracPart].map(d => ONES[+d]).join(' ');
  return `${lead} Komma ${tail}`;
}

class Normalizer {
  constructor(isWord, tables) {
    this.isWord = isWord;
    this.abbreviations = {};
    for (const cols of tables.abbreviations) this.abbreviations[cols[0].toLowerCase()] = [cols[1], cols[2]];
    this.units = {}; this.exactUnits = {};
    for (const cols of tables.units) {
      const entry = [cols[1], cols[2]];
      if (cols.length >= 4 && cols[3] === 'exact') this.exactUnits[cols[0]] = entry;
      else this.units[cols[0].toLowerCase()] = entry;
    }
    this.endings = Object.fromEntries(tables.endings.map(c => [c[0], c[1] ?? '']));
    this.chat = Object.fromEntries(tables.chat.map(c => [c[0], c[1] ?? '']));
  }

  normalize(input) {
    let text = replaceMappedChars(input.normalize('NFC'));
    text = text.replace(/<[^>]{1,40}>/g, ' ');
    text = text.replace(/\.{3,}/g, '…');
    text = text.replace(/\s*[-—]{2,}\s*/g, ' — ');
    text = text.replace(/\s+-\s+/g, ' — ');
    for (const [pat, repl] of MULTI_ABBR) text = text.replace(pat, repl);

    text = text.replace(/https?:\/\/(?:www\.)?/gi, '');
    text = text.replace(/\bwww\./gi, 'w w w punkt ');
    const endingPat = Object.keys(this.endings).sort((a,b)=>b.length-a.length).map(escapeRe).join('|');
    if (endingPat) {
      text = text.replace(new RegExp(`\\b([A-Za-zÄÖÜäöüß0-9_-]+)\\.(${endingPat})\\b`, 'gi'),
        (m, host, ext) => this.replaceDomain(host, ext));
    }

    text = text.replace(/(?<pre>\b(?:am|zum|vom|im|seit|ab|den|dem)\s+)?(?<day>[1-3]?\d)\.(?<mon>[01]?\d)\.(?<year>\d{4})\b/giu,
      (...args) => this.replaceNumericDate(args.at(-1)));
    text = text.replace(new RegExp(`(?<pre>\\b(?:am|zum|vom|im|seit|ab|den|dem|der|die|das)\\s+)?(?<day>[1-3]?\\d)\\.\\s*(?<mon>${MONTH_RE})\\.?(?:\\s+(?<year>(?:1\\d|20)\\d{2}))?\\b`, 'giu'),
      (...args) => this.replaceNamedDate(args.at(-1)));

    text = text.replace(/\b(?<h>[0-2]?\d)[:.](?<m>[0-5]\d)\s*Uhr\b/g, (...args) => this.replaceTime(args.at(-1)));
    text = text.replace(/\b(?<h>[0-2]?\d):(?<m>[0-5]\d)\b/g, (...args) => this.replaceTime(args.at(-1)));

    text = text.replace(/(?<num>\d{1,3}(?:\.\d{3})+|\d+)(?:,(?<cents>\d{1,2}))?\s*(?<cur>€|\$|£|¥|\b(?:EUR|USD|GBP|CHF|JPY)\b)/g,
      (...args) => this.replaceCurrency(args.at(-1)));
    text = text.replace(/(?<cur>€|\$|£|¥)\s*(?<num>\d{1,3}(?:\.\d{3})+|\d+)(?:,(?<cents>\d{1,2}))?\b/g,
      (...args) => this.replaceCurrency(args.at(-1)));

    text = text.replace(/(?<!\d)1\/2(?!\d)/g, 'ein halb').replace(/(?<!\d)1\/3(?!\d)/g, 'ein drittel')
      .replace(/(?<!\d)2\/3(?!\d)/g, 'zwei drittel').replace(/(?<!\d)1\/4(?!\d)/g, 'ein viertel')
      .replace(/(?<!\d)3\/4(?!\d)/g, 'drei viertel');

    text = text.replace(/(?<neg>-)?(?<num>\d{1,3}(?:\.\d{3})+|\d+)(?:,(?<frac>\d+))?\s*%/g,
      (...args) => this.replacePercent(args.at(-1)));

    const allUnits = [...new Set([...Object.keys(this.units), ...Object.keys(this.exactUnits)])].sort((a,b)=>b.length-a.length);
    if (allUnits.length) {
      const unitPat = allUnits.map(escapeRe).join('|');
      text = text.replace(new RegExp(`(?<neg>-)?(?<num>\\d{1,3}(?:\\.\\d{3})+|\\d+)(?:,(?<frac>\\d+))?\\s*(?<unit>${unitPat})(?![A-Za-zÄÖÜäöüß0-9/])`, 'gi'),
        (...args) => this.replaceUnit(args.at(-1)));
    }

    text = text.replace(/\b([A-Za-zÄÖÜäöüß]{2,5})\.(?=\s+[A-Za-zÄÖÜäöüß0-9]|\s*[,;:!?\)]|$)/g,
      (m, raw) => this.replaceAbbr(raw, m));

    text = text.replace(/\b(?<a>\d{1,4})\s*[-—]\s*(?<b>\d{1,4})\b/g,
      (m, a, b) => `${this.speakNumberOrYear(+a)} bis ${this.speakNumberOrYear(+b)}`);

    text = text.replace(/(?<pre>\b(?:am|zum|vom|im|seit|ab|den|dem|des|der|die|das|einem|einen|eine|ein)\s+)?(?<num>\d{1,3})\.(?=\s+[A-Za-zÄÖÜäöüß])/giu,
      (...args) => this.replaceOrdinal(args.at(-1)));

    text = text.replace(/\b(?<pre>Jahr|Jahre|Jahren|seit|bis|ab|um|zwischen|nach|vor|Ende|Anfang|Mitte)\s+(?<year>(?:1[1-9]|20)\d{2})\b/giu,
      (m, pre, year) => `${pre} ${yearWords(+year)}`);

    text = text.replace(/\b\d{1,3}(?:\.\d{3})+\b/g, m => cardinal(cleanInt(m)));
    text = text.replace(/(?<neg>-)?(?<int>\d+),(?<frac>\d+)\b/g,
      (m, neg, intPart, frac) => (neg ? 'minus ' : '') + decimalWords(intPart, frac));
    text = text.replace(/(?<!\w)(?<neg>-)?(?<num>\d+)\b/g,
      (m, neg, num) => (neg ? 'minus ' : '') + this.speakStandaloneInt(+num));

    for (const [sym, word] of Object.entries(SYMBOL_WORDS)) if (text.includes(sym)) text = text.replaceAll(sym, ` ${word} `);
    return text.replace(/\s+/g, ' ').trim();
  }

  speakNumberOrYear(n) { return n >= 1900 && n <= 2099 ? yearWords(n) : cardinal(n); }
  speakStandaloneInt(n) { return n >= 1900 && n <= 1999 ? yearWords(n) : cardinal(n); }
  replaceDomain(host, extRaw) {
    const ext = extRaw.toLowerCase();
    const extSpoken = (this.endings[ext] ?? 'letters') === 'letters' ? [...ext.toUpperCase()].join(' ') : ext;
    return `${host} punkt ${extSpoken}`;
  }
  replaceNumericDate(g) {
    const pre = g.pre ?? '';
    const day = +g.day, mon = +g.mon, year = +g.year;
    if (!(day >= 1 && day <= 31 && mon >= 1 && mon <= 12)) return g[0] ?? `${pre}${g.day}.${g.mon}.${g.year}`;
    const ending = DATIVE_PREP.has(pre.trim().toLowerCase()) ? 'en' : 'er';
    return `${pre}${ordinalWord(day, ending)} ${MONTHS[mon-1]} ${yearWords(year)}`;
  }
  replaceNamedDate(g) {
    const pre = g.pre ?? '';
    const day = +g.day;
    if (!(day >= 1 && day <= 31)) return `${pre}${g.day}. ${g.mon}`;
    const mon = MONTH_MAP[g.mon.toLowerCase()];
    const preLow = pre.trim().toLowerCase();
    const ending = DATIVE_PREP.has(preLow) ? 'en' : WEAK_ART.has(preLow) ? 'e' : 'er';
    return `${pre}${ordinalWord(day, ending)} ${mon}${g.year ? ' ' + yearWords(+g.year) : ''}`;
  }
  replaceTime(g) {
    const h = +g.h, mins = +g.m;
    if (h > 24 || mins > 59) return `${g.h}:${g.m}`;
    const hw = h === 1 ? 'ein' : cardinal(h);
    return mins === 0 ? `${hw} Uhr` : `${hw} Uhr ${cardinal(mins)}`;
  }
  replaceCurrency(g) {
    const info = CURRENCY[g.cur] ?? CURRENCY[g.cur?.toUpperCase()];
    if (!info) return g[0] ?? '';
    const [sg, pl] = info;
    const num = cleanInt(g.num);
    let main = `${cardinal(num, false, true)} ${num === 1 ? sg : pl}`;
    if (g.cents != null) {
      const cVal = g.cents.length === 1 ? parseInt(g.cents.padEnd(2, '0'), 10) : parseInt(g.cents, 10);
      if (cVal > 0) return `${main} ${cardinal(cVal)}`;
    }
    return main;
  }
  replacePercent(g) {
    const neg = g.neg ? 'minus ' : '';
    if (g.frac != null) return `${neg}${decimalWords(g.num.replaceAll('.', ''), g.frac)} Prozent`;
    return `${neg}${cardinal(cleanInt(g.num), false, true)} Prozent`;
  }
  replaceUnit(g) {
    let entry;
    if (this.exactUnits[g.unit]) entry = this.exactUnits[g.unit];
    else if (this.units[g.unit.toLowerCase()]) entry = this.units[g.unit.toLowerCase()];
    else return `${g.neg ?? ''}${g.num}${g.frac ? ',' + g.frac : ''}${g.unit}`;
    const [sg, pl] = entry;
    const neg = g.neg ? 'minus ' : '';
    if (g.frac != null) return `${neg}${decimalWords(g.num.replaceAll('.', ''), g.frac)} ${pl}`;
    const val = cleanInt(g.num);
    const fem = ['Minute','Stunde','Sekunde','Millisekunde','Kilowattstunde'].includes(sg);
    return `${neg}${cardinal(val, fem, true)} ${val === 1 ? sg : pl}`;
  }
  replaceAbbr(raw, original) {
    const entry = this.abbreviations[raw.toLowerCase()];
    return entry ? entry[1] : original;
  }
  replaceOrdinal(g) {
    const pre = g.pre ?? '';
    const num = +g.num;
    if (num === 0 || num > 999) return `${pre}${g.num}.`;
    const preLow = pre.trim().toLowerCase();
    const ending = DATIVE_PREP.has(preLow) ? 'en' : WEAK_ART.has(preLow) ? 'e' : 'er';
    return `${pre}${ordinalWord(num, ending)}`;
  }

  *clauses(input) {
    const text = this.normalize(input);
    let tokens = [];
    let i = 0;
    while (i < text.length) {
      const ch = text[i];
      if (/\s/.test(ch)) { i++; continue; }
      if (PUNCT_SET.has(ch)) {
        if (ch === "'" && i > 0 && i + 1 < text.length && isAlpha(text[i-1]) && isAlpha(text[i+1])) {
          // Apostrophe inside contractions is part of the word regex below.
        } else {
          if (tokens.length) { yield [false, tokens]; tokens = []; }
          yield [true, ch]; i++; continue;
        }
      }
      DE_WORD_RE.lastIndex = i;
      const m = DE_WORD_RE.exec(text);
      if (m && m.index === i) {
        const rawWord = m[0];
        i += rawWord.length;
        for (const part of this.classify(rawWord)) tokens.push(part);
        continue;
      }
      i++;
    }
    if (tokens.length) yield [false, tokens];
  }

  classify(rawWord) {
    if (rawWord.includes('-')) {
      const low = rawWord.toLowerCase();
      if (this.isWord(low)) return [['word', low]];
      return rawWord.split('-').filter(Boolean).flatMap(part => this.classify(part));
    }
    const low = rawWord.toLowerCase();
    if (this.chat[low]) {
      const val = this.chat[low];
      if (val.startsWith('*')) return [['spell', val.slice(1).toLowerCase()]];
      return val.split(/\s+/).map(w => ['word', w.toLowerCase()]);
    }
    const isUpper = UPPER_RE.test(rawWord) && rawWord.toUpperCase() === rawWord;
    if (isUpper && rawWord.length >= 2) {
      if (INITIALISMS.has(rawWord)) return [['spell', low]];
      if (rawWord.length <= 5 && !this.isWord(low)) return [['spell', low]];
    }
    if (rawWord.length === 1 && isAlpha(rawWord)) return [['spell', low]];
    if (rawWord.length >= 2 && rawWord.length <= 4 && ![...low].some(c => 'aeiouyäöü'.includes(c)) && !this.isWord(low)) return [['spell', low]];
    return [['word', rawWord]];
  }
}

/* ------------------------- German morphology ------------------------- */

const SUFFIXES = [
  ['schaften',tupleP('ʃ','a','f','t','ə','n')], ['schaft',tupleP('ʃ','a','f','t')],
  ['keiten',tupleP('k','aɪ','t','ə','n')], ['heiten',tupleP('h','aɪ','t','ə','n')],
  ['ungen',tupleP('ʊ','ŋ','ə','n')], ['innen',tupleP('ɪ','n','ə','n')],
  ['liche',tupleP('l','ɪ','ç','ə')], ['lichen',tupleP('l','ɪ','ç','ə','n')], ['licher',tupleP('l','ɪ','ç','ɐ')],
  ['liches',tupleP('l','ɪ','ç','ə','s')], ['lichem',tupleP('l','ɪ','ç','ə','m')],
  ['ische',tupleP('ɪ','ʃ','ə')], ['ischen',tupleP('ɪ','ʃ','ə','n')], ['ischer',tupleP('ɪ','ʃ','ɐ')], ['isches',tupleP('ɪ','ʃ','ə','s')],
  ['keit',tupleP('k','aɪ','t')], ['heit',tupleP('h','aɪ','t')], ['lich',tupleP('l','ɪ','ç')], ['isch',tupleP('ɪ','ʃ')],
  ['chen',tupleP('ç','ə','n')], ['lein',tupleP('l','aɪ','n')],
  ['bare',tupleP('b','aː','ʁ','ə')], ['baren',tupleP('b','aː','ʁ','ə','n')], ['bar',tupleP('b','aː','ɐ')],
  ['ung',tupleP('ʊ','ŋ')], ['ige',tupleP('ɪ','ɡ','ə')], ['igen',tupleP('ɪ','ɡ','ə','n')], ['iger',tupleP('ɪ','ɡ','ɐ')],
  ['iges',tupleP('ɪ','ɡ','ə','s')], ['ig',tupleP('ɪ','ç')], ['in',tupleP('ɪ','n')], ['ern',tupleP('ɐ','n')],
  ['en',tupleP('ə','n')], ['er',tupleP('ɐ')], ['es',tupleP('ə','s')], ['em',tupleP('ə','m')],
  ['te',tupleP('t','ə')], ['ten',tupleP('t','ə','n')], ['st',tupleP('s','t')], ['e',tupleP('ə')], ['n',tupleP('n')], ['s',tupleP('s')], ['t',tupleP('t')]
];
const FUGEN = [
  ['',[]], ['s',tupleP('s')], ['es',tupleP('ə','s')], ['n',tupleP('n')], ['en',tupleP('ə','n')], ['er',tupleP('ɐ')], ['e',tupleP('ə')]
];
function demote(phones) { return phones.map(([ph, st]) => [ph, st === 1 ? 2 : st]); }
function ensurePrimary(phones) {
  if (phones.some(([, st]) => st === 1)) return phones.slice();
  const out = phones.map(x => x.slice());
  for (let i = 0; i < out.length; i++) {
    if (VOWEL_SET.has(out[i][0]) && !['ə','ɐ'].includes(out[i][0])) { out[i][1] = 1; return out; }
  }
  return out;
}
function joinSeam(left, right) {
  if (!left?.length || !right?.length) return [...(left??[]), ...(right??[])];
  const l = left.map(x=>x.slice()), r = right.map(x=>x.slice());
  if (l.at(-1)[0] === r[0][0] && !VOWEL_SET.has(l.at(-1)[0])) l.pop();
  return [...l, ...r];
}
function derive(word, lookup, compoundLookup) {
  if (word.length < 4) return null;
  if (compoundLookup && word.length >= 7) {
    const res = splitCompound(word, compoundLookup, 0);
    if (res) return res;
  }
  for (const [suffix, phones] of SUFFIXES) {
    if (word.length > suffix.length + 2 && word.endsWith(suffix)) {
      const stem = word.slice(0, -suffix.length);
      let base = lookup(stem);
      if (base == null && ['s','n','t','st'].includes(suffix)) continue;
      if (base == null && !stem.endsWith('e')) {
        base = lookup(stem + 'e');
        if (base != null && base.at(-1)[0] === 'ə') base = base.slice(0, -1);
      }
      if (base != null) {
        base = base.map(x=>x.slice());
        if (phones.length && VOWEL_SET.has(phones[0][0]) && base.length) {
          const last = base.at(-1)[0];
          if (last === 'p' && stem.endsWith('b')) base[base.length-1] = ['b',0];
          else if (last === 't' && stem.endsWith('d')) base[base.length-1] = ['d',0];
          else if (last === 'k' && stem.endsWith('g')) base[base.length-1] = ['ɡ',0];
          else if (last === 's' && stem.endsWith('s') && !stem.endsWith('ss')) base[base.length-1] = ['z',0];
        }
        return joinSeam(base, phones);
      }
    }
  }
  if (compoundLookup && word.length >= 6) return splitCompound(word, compoundLookup, 0);
  return null;
}
function splitCompound(word, lookup, depth=0) {
  if (depth > 2 || word.length < 6) return null;
  let best = null;
  for (let cut = 3; cut < word.length - 2; cut++) {
    const leftRaw = word.slice(0, cut), rightRaw = word.slice(cut);
    for (const [fuge, fugePhones] of FUGEN) {
      if (fuge && !rightRaw.startsWith(fuge)) continue;
      const headStr = rightRaw.slice(fuge.length);
      if (headStr.length < 3) continue;
      const leftP = lookup(leftRaw);
      if (leftP == null) continue;
      let rightP = lookup(headStr);
      if (rightP == null && depth < 1 && headStr.length >= 7) rightP = splitCompound(headStr, lookup, depth + 1);
      if (rightP == null) continue;
      const score = [fuge.length === 0 ? 1 : 0, Math.min(leftRaw.length, headStr.length), headStr.length];
      if (!best || lexGreater(score, best[0])) {
        const leftStressed = ensurePrimary(leftP);
        const rightDemoted = demote(rightP);
        const combined = fugePhones.length ? joinSeam(joinSeam(leftStressed, fugePhones), rightDemoted) : joinSeam(leftStressed, rightDemoted);
        best = [score, combined];
      }
    }
  }
  return best ? best[1] : null;
}
function lexGreater(a,b) {
  for (let i=0;i<a.length;i++) { if (a[i]!==b[i]) return a[i]>b[i]; }
  return false;
}

/* ------------------------- compact pure-JS BiGRU-CTC G2P ------------------------- */

function sigmoid(x) { return 1 / (1 + Math.exp(-x)); }
function layerNormRows(x, rows, width, weight, bias) {
  const out = new Float32Array(x.length);
  for (let r=0;r<rows;r++) {
    const off=r*width;
    let mean=0; for (let i=0;i<width;i++) mean += x[off+i];
    mean /= width;
    let variance=0; for (let i=0;i<width;i++) { const d=x[off+i]-mean; variance += d*d; }
    variance /= width;
    const inv = 1/Math.sqrt(variance+1e-5);
    for (let i=0;i<width;i++) out[off+i] = (x[off+i]-mean)*inv*weight[i]+bias[i];
  }
  return out;
}
function convRows(x, rows, width, weight, bias, kernel) {
  const pad = Math.floor(kernel/2);
  const out = new Float32Array(rows*width);
  for (let t=0;t<rows;t++) {
    for (let o=0;o<width;o++) {
      let sum = bias[o];
      for (let k=0;k<kernel;k++) {
        const tt=t+k-pad;
        if (tt<0 || tt>=rows) continue;
        const inBase=tt*width, wBase=(o*width)*kernel+k;
        for (let i=0;i<width;i++) sum += x[inBase+i] * weight[wBase+i*kernel];
      }
      out[t*width+o]=sum;
    }
  }
  return out;
}
function matmulTransposeAdd(x, rows, inWidth, weight, outWidth, bias) {
  const out = new Float32Array(rows*outWidth);
  for (let t=0;t<rows;t++) {
    for (let o=0;o<outWidth;o++) {
      let sum=bias ? bias[o] : 0;
      const xb=t*inWidth, wb=o*inWidth;
      for (let i=0;i<inWidth;i++) sum += x[xb+i]*weight[wb+i];
      out[t*outWidth+o]=sum;
    }
  }
  return out;
}
function gru(x, rows, inWidth, hidden, wIh, wHh, bIh, bHh, reverse) {
  const inputs = matmulTransposeAdd(x, rows, inWidth, wIh, hidden*3, bIh);
  const out = new Float32Array(rows*hidden);
  const state = new Float32Array(hidden);
  const recurrent = new Float32Array(hidden*3);
  for (let step=0;step<rows;step++) {
    const t = reverse ? rows-1-step : step;
    for (let g=0;g<hidden*3;g++) {
      let sum=bHh[g];
      const wb=g*hidden;
      for (let j=0;j<hidden;j++) sum += wHh[wb+j]*state[j];
      recurrent[g]=sum;
    }
    const ib=t*hidden*3, ob=t*hidden;
    for (let j=0;j<hidden;j++) {
      const reset=sigmoid(inputs[ib+j]+recurrent[j]);
      const update=sigmoid(inputs[ib+hidden+j]+recurrent[hidden+j]);
      const candidate=Math.tanh(inputs[ib+2*hidden+j]+reset*recurrent[2*hidden+j]);
      state[j]=(1-update)*candidate+update*state[j];
      out[ob+j]=state[j];
    }
  }
  return out;
}
function concatFeatures(a,b,rows,width) {
  const out=new Float32Array(rows*width*2);
  for (let r=0;r<rows;r++) {
    out.set(a.subarray(r*width,(r+1)*width),r*width*2);
    out.set(b.subarray(r*width,(r+1)*width),r*width*2+width);
  }
  return out;
}

class G2PModel {
  constructor(settings, tensors) {
    this.settings=settings; this.w=tensors;
    this.letters={};
    [...settings.letters].forEach((ch,i)=>{this.letters[ch]=i+1;});
    this.symbols=settings.symbols;
  }
  spellable(word) {
    let out='';
    for (const ch of word.normalize('NFC').toLowerCase()) {
      if (this.letters[ch] != null) out += ch;
      else for (const c of ch.normalize('NFKD')) if (this.letters[c] != null) out += c;
    }
    return out.replace(/^'+|'+$/g,'');
  }
  logits(word) {
    const {slots,convs,layers,hidden}=this.settings;
    const width=this.settings.width;
    const ids=[...word].map(c=>this.letters[c]);
    const rows=ids.length*slots;
    let x=new Float32Array(rows*width);
    const embed=this.w.embed__weight.data, slot=this.w.slot.data;
    for (let i=0;i<ids.length;i++) for (let s=0;s<slots;s++) {
      const row=(i*slots+s)*width, eb=ids[i]*width, sb=s*width;
      for (let d=0;d<width;d++) x[row+d]=embed[eb+d]+slot[sb+d];
    }
    let curWidth=width;
    for (let block=0;block<convs;block++) {
      const normed=layerNormRows(x,rows,curWidth,this.w[`norms__${block}__weight`].data,this.w[`norms__${block}__bias`].data);
      const conv=convRows(normed,rows,curWidth,this.w[`convs__${block}__weight`].data,this.w[`convs__${block}__bias`].data,this.settings.kernel);
      for (let i=0;i<x.length;i++) x[i]+=Math.max(conv[i],0);
    }
    for (let layer=0;layer<layers;layer++) {
      const parts=[];
      for (const [suffix,reverse] of [['',false],['_reverse',true]]) {
        parts.push(gru(x,rows,curWidth,hidden,this.w[`gru__weight_ih_l${layer}${suffix}`].data,this.w[`gru__weight_hh_l${layer}${suffix}`].data,
          this.w[`gru__bias_ih_l${layer}${suffix}`].data,this.w[`gru__bias_hh_l${layer}${suffix}`].data,reverse));
      }
      x=concatFeatures(parts[0],parts[1],rows,hidden);
      curWidth=hidden*2;
    }
    return matmulTransposeAdd(x,rows,curWidth,this.w.out__weight.data,this.w.out__weight.shape[0],this.w.out__bias.data);
  }
  predict(input) {
    const word=this.spellable(input);
    if (!word) return [];
    const logits=this.logits(word);
    const classes=this.w.out__weight.shape[0];
    const rows=logits.length/classes;
    const out=[]; let previous=0;
    for (let r=0;r<rows;r++) {
      let label=0, best=-Infinity;
      for (let c=0;c<classes;c++) {
        const v=logits[r*classes+c];
        if (v>best) {best=v;label=c;}
      }
      if (label!==previous && label!==0) {
        const tok=this.symbols[label-1];
        const stress=tok[0]==='ˈ'?1:tok[0]==='ˌ'?2:0;
        const phone=stress?tok.slice(1):tok;
        if (PHONE_SET.has(phone)) out.push([phone,VOWEL_SET.has(phone)?stress:0]);
      }
      previous=label;
    }
    return out;
  }
}

/* ------------------------- phonemizer engine ------------------------- */

export class GermanPhonemizer {
  constructor(lexiconText, tables, g2pSettings, g2pTensors) {
    this.lexicon=new Lexicon(lexiconText);
    this.exceptions={};
    for (const cols of tables.exceptions) if (cols[0].trim().split(/\s+/).length===1) this.exceptions[cols[0].toLowerCase()]=parseSpacedPhones(cols[1]);
    this.functions={};
    for (const cols of tables.functionWords) this.functions[cols[0]]=[cols[1],parseSpacedPhones(cols[2]),cols[3]?parseSpacedPhones(cols[3]):null];
    this.letters={};
    for (const cols of tables.letters) this.letters[cols[0]]=parseSpacedPhones(cols[1]);
    this.caseLexicon={};
    for (const cols of tables.caseLexicon) this.caseLexicon[cols[0]]=parseSpacedPhones(cols[1]);
    this.model=new G2PModel(g2pSettings,g2pTensors);
    this.normalizer=new Normalizer(w=>this.isWord(w),tables);
    this.cache=new Map();
  }
  isWord(word) {
    const w=word.toLowerCase();
    return w in this.exceptions || this.lexicon.lookup(w)!=null || w in this.functions;
  }
  known(word) {
    if (word in this.exceptions) return this.exceptions[word];
    return this.lexicon.lookup(word);
  }
  compoundPart(part) { return part.length < 3 ? null : this.known(part); }
  spell(letters) {
    const out=[];
    for (const ch of letters.toLowerCase()) if (this.letters[ch]) out.push(...this.letters[ch]);
    return out.length ? settleStress(out) : [];
  }
  word(token) {
    const w=token.toLowerCase();
    if (this.cache.has(w)) return this.cache.get(w);
    let phones=this.known(w);
    if (phones==null) phones=derive(w,x=>this.known(x),x=>this.compoundPart(x));
    if (phones==null && w.includes("'")) {
      if (w.endsWith("'s") && w.length>2) {
        const base=this.known(w.slice(0,-2)) ?? derive(w.slice(0,-2),x=>this.known(x),x=>this.compoundPart(x));
        if (base!=null) phones=[...base,['s',0]];
      }
    }
    if (phones==null && this.model) phones=this.model.predict(w);
    if (!phones?.length) phones=this.spell(w);
    phones=settleStress(phones ?? []);
    if (this.cache.size<10000) this.cache.set(w,phones);
    return phones;
  }
  pieces(text) {
    const out=[];
    for (const [isPunct,value] of this.normalizer.clauses(text)) {
      if (isPunct) {out.push([true,value]); continue;}
      const units=[];
      for (const [idxTok,[kind,rawTok]] of value.entries()) {
        const tok=rawTok.toLowerCase();
        if (kind==='spell' && !(tok in this.exceptions)) {
          const phones=this.spell(tok);
          if (phones.length) units.push({phones,keepStress:true,stressClass:'content',finalPhones:null});
        } else {
          if (idxTok>0 && rawTok in this.caseLexicon) {
            units.push({phones:settleStress(this.caseLexicon[rawTok]),keepStress:false,stressClass:'content',finalPhones:null});
          } else if (tok in this.exceptions) {
            units.push({phones:this.word(tok),keepStress:true,stressClass:'content',finalPhones:null});
          } else if (tok in this.functions) {
            const [cls,form,finalForm]=this.functions[tok];
            units.push({phones:form,keepStress:false,stressClass:cls,finalPhones:finalForm});
          } else {
            const phones=this.word(tok);
            if (phones.length) units.push({phones,keepStress:false,stressClass:'content',finalPhones:null});
          }
        }
      }
      if (units.length) {
        const last=units[units.length-1];
        if (last.stressClass==='uf' && last.finalPhones) last.phones=last.finalPhones;
        const groups=units.map(u=>u.phones).filter(g=>g.length);
        if (groups.length) out.push([false,groups]);
      }
    }
    return out;
  }
  phonemize(text) { return tokenizePieces(this.pieces(text)); }
}

export function tokenizePieces(pieces) {
  const symbols=[BOS], stress=[0], unknown=[];
  for (const [punctuation,value] of pieces) {
    if (punctuation) {
      if (symbols.at(-1)!==value) {symbols.push(value);stress.push(0);}
      continue;
    }
    for (const word of value) {
      if (PHONE_SET.has(symbols.at(-1)) || symbols.at(-1)===UNK) {symbols.push(SP);stress.push(0);}
      for (const [phone,level] of word) {
        if (PHONE_SET.has(phone)) {symbols.push(phone);stress.push(level);}
        else {unknown.push(phone);symbols.push(UNK);stress.push(0);}
      }
    }
  }
  symbols.push(EOS); stress.push(0);
  if (!symbols.some(s=>PHONE_SET.has(s)||s===UNK)) throw new Error('Der Text enthält nichts Aussprechbares.');
  return {symbols,ids:symbols.map(s=>SYMBOL_TO_ID[s]),stress,unknown};
}

async function fetchDecompressed(url) {
  const response=await fetch(url);
  if (!response.ok) throw new Error(`${url}: HTTP ${response.status}`);
  const stream=response.body.pipeThrough(new DecompressionStream('gzip'));
  return new Uint8Array(await new Response(stream).arrayBuffer());
}
function parseG2PTensors(manifest, bytes) {
  const all=new Float32Array(bytes.buffer,bytes.byteOffset,bytes.byteLength/4);
  const out={};
  for (const [name,info] of Object.entries(manifest.tensors)) {
    out[name]={shape:info.shape,data:all.slice(info.offset,info.offset+info.size)};
  }
  return out;
}
export async function loadGermanPhonemizer(base='./data/') {
  const [lexBytes,g2pBytes,tables,manifest]=await Promise.all([
    fetchDecompressed(base+'lexicon.tsv.gz'),
    fetchDecompressed(base+'g2p.bin.gz'),
    fetch(base+'tables.json').then(r=>{if(!r.ok)throw new Error('tables.json fehlt');return r.json();}),
    fetch(base+'g2p_manifest.json').then(r=>{if(!r.ok)throw new Error('g2p_manifest.json fehlt');return r.json();})
  ]);
  const decoder=new TextDecoder('utf-8');
  const tensors=parseG2PTensors(manifest,g2pBytes);
  return new GermanPhonemizer(decoder.decode(lexBytes),tables,manifest.settings,tensors);
}
