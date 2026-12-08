// Opt-in word suggestions for Hindi (Devanagari) text. Same algorithm as htr/lexicon.py (keep in sync):
// a recognised word that is not in the lexicon is replaced by the closest lexicon word within edit distance 1
// (4 to 7 letters) or 2 (longer), ties broken by frequency. Words with no close match are left alone.
// Measured: it helps on common words and hurts on names and rare words, so it is off by default.
const NLP = { freq: null, index: null, loading: null };
const nlpMaxDist = n => n < 4 ? 0 : n <= 7 ? 1 : 2;
const nlpIsWord = w => /^[ऀ-ॿ]+$/.test(w);
function nlpDeletes(w, d) {
  const out = new Set([w]); let frontier = [w];
  for (let k = 0; k < d; k++) {
    const next = [];
    for (const x of frontier) for (let i = 0; i < x.length; i++) { const y = x.slice(0, i) + x.slice(i + 1); if (!out.has(y)) { out.add(y); next.push(y); } }
    frontier = next;
  }
  return out;
}
function nlpDistance(a, b, limit) {
  if (Math.abs(a.length - b.length) > limit) return limit + 1;
  let prev = Array.from({ length: b.length + 1 }, (_, j) => j);
  for (let i = 1; i <= a.length; i++) {
    const cur = [i]; let mn = i;
    for (let j = 1; j <= b.length; j++) { cur[j] = Math.min(prev[j] + 1, cur[j-1] + 1, prev[j-1] + (a[i-1] !== b[j-1] ? 1 : 0)); if (cur[j] < mn) mn = cur[j]; }
    if (mn > limit) return limit + 1;
    prev = cur;
  }
  return prev[b.length];
}
function nlpLoad() {
  if (!NLP.loading) NLP.loading = fetch("lexicon_hi.json").then(r => r.json()).then(rows => {
    NLP.freq = new Map(rows); NLP.index = new Map(); NLP.known = new Set();
    for (const [w] of rows) for (const k of nlpDeletes(w, nlpMaxDist(w.length))) { const a = NLP.index.get(k); if (a) a.push(w); else NLP.index.set(k, [w]); }
    return fetch("lexicon_hi_known.json").then(r => r.json()).then(ws => { NLP.known = new Set(ws); }).catch(() => {});   // more valid words: never split these
  }).catch(() => { NLP.freq = new Map(); NLP.index = new Map(); NLP.known = new Set(); });
  return NLP.loading;
}
function nlpCorrectWord(w) {
  if (NLP.freq.has(w) || !nlpIsWord(w)) return w;
  const d = nlpMaxDist(w.length); if (d === 0) return w;
  const cands = new Set();
  for (const k of nlpDeletes(w, d)) { const a = NLP.index.get(k); if (a) a.forEach(c => cands.add(c)); }
  let best = w, bd = Infinity, bf = -1;
  for (const c of cands) { const dist = nlpDistance(w, c, d); if (dist > d) continue; const f = NLP.freq.get(c); if (dist < bd || (dist === bd && f > bf)) { best = c; bd = dist; bf = f; } }
  return best;
}
// words: [{text, minp}] from ctcDecode. Only words the recogniser was unsure of (minp < tau) are touched.
function nlpSuggest(words, tau = 0.9) {
  const out = words.map(w => ({ raw: w.text, text: w.minp < tau ? nlpCorrectWord(w.text) : w.text }));
  return { text: out.map(w => w.text).join(" "), changed: out.filter(w => w.text !== w.raw) };
}

// ---------------------------------------------------------------------------------------------------------------
// Default clean-up for Hindi output: repairs the typical handwriting errors of this model, which are words glued
// together ("ननमस्तेजी") and stray letters at the edges of a line. Each space-free token that is NOT already a known
// word is explained as a sequence of lexicon words (Viterbi search, cheapest explanation wins):
//   * a lexicon word costs 1 + 0.35 * ln(maxFreq / freq): common words are cheap;
//   * a word of 4+ letters may be 1 edit away from the lexicon word (matra slips), +2.5;
//   * up to 2 stray letters may be dropped from the start and from the end of the token, 2 each.
// A token is changed only if EVERY letter is explained this way and the explanation has 2+ words or a dropped
// letter; tokens that stay unexplained (names, rare words) are left exactly as read. Never applied to Punjabi.
const NLPC = { drop: 2, fuzzy: 2.5, minLen: 6, maxPiece: 14, maxDrop: 1, minFreq: 20, fuzzyOn: false };
const nlpWordCost = f => 1 + 0.35 * Math.log(NLP.maxF / f);
function nlpPieceOptions(p) {                      // lexicon words this piece can be: [{word, cost}]
  const f = NLP.freq.get(p);
  if (f) return f >= NLPC.minFreq ? [{ word: p, cost: nlpWordCost(f), fuzzy: false }] : [];
  if (!NLPC.fuzzyOn || p.length < 4) return [];
  const cands = new Set();
  for (const k of nlpDeletes(p, 1)) { const a = NLP.index.get(k); if (a) a.forEach(c => cands.add(c)); }
  let best = null;
  for (const c of cands) {
    if (nlpDistance(p, c, 1) > 1) continue;
    const cost = nlpWordCost(NLP.freq.get(c)) + NLPC.fuzzy;
    if (!best || cost < best.cost) best = { word: c, cost, fuzzy: true };
  }
  return best ? [best] : [];
}
function nlpSegment(tok) {                         // best explanation of one token, or null
  if (tok.length < NLPC.minLen || !nlpIsWord(tok) || NLP.freq.has(tok) || (NLP.known && NLP.known.has(tok))) return null;
  if (!NLP.maxF) NLP.maxF = Math.max(...NLP.freq.values());
  const n = tok.length, INF = 1e9;
  // best[i]: cheapest way to explain tok[0..i) ending exactly at a word boundary (or start drops)
  const best = Array(n + 1).fill(INF), back = Array(n + 1).fill(null);
  for (let d = 0; d <= Math.min(NLPC.maxDrop, n); d++) { best[d] = d * NLPC.drop; back[d] = { from: -1, drop: d }; }
  for (let j = 0; j < n; j++) {
    if (best[j] >= INF) continue;
    for (let i = j + 2; i <= Math.min(n, j + NLPC.maxPiece); i++) {
      for (const o of nlpPieceOptions(tok.slice(j, i))) {
        const c = best[j] + o.cost;
        if (c < best[i]) { best[i] = c; back[i] = { from: j, word: o.word }; }
      }
    }
  }
  let end = -1, endCost = INF;                     // allow up to 2 stray letters after the last word
  for (let d = 0; d <= Math.min(NLPC.maxDrop, n); d++) { const c = best[n - d] + d * NLPC.drop; if (c < endCost) { endCost = c; end = n - d; } }
  if (endCost >= INF) return null;
  const words = []; let i = end;
  while (i > 0 && back[i] && back[i].from >= 0) { words.push(back[i].word); i = back[i].from; }
  if (!words.length) return null;
  words.reverse();
  const out = words.join(" "), dropped = tok.length - end > 0 || i > 0;
  if (words.length < 2 && !dropped) return null;   // a lone fuzzy match is the opt-in correction's job, not this one
  return out;
}
// text: one recognised line. Returns {text, changed:[{from,to}]}.
function nlpClean(text) {
  if (!NLP.freq || !NLP.freq.size) return { text, changed: [] };
  const changed = [];
  const out = text.split(" ").map(tok => {
    const m = tok.match(/^([^ऀ-ॿ]*)([ऀ-ॿ]+)([^ऀ-ॿ]*)$/);   // keep punctuation around the word
    if (!m) return tok;
    const seg = nlpSegment(m[2]);
    if (!seg) return tok;
    changed.push({ from: tok, to: m[1] + seg + m[3] });
    return m[1] + seg + m[3];
  }).join(" ");
  return { text: out, changed };
}
