// Shared page-scanning code (used by index.html and collect.html).
// Pipeline: photo -> estimate skew and straighten -> find ink -> remove ruled-paper lines -> split into text
// lines -> per line: flatten lighting, crop, scale to 32 px -> recognise -> insert spaces at word gaps.
let IMG_H = 32;   // model input height; set from charset.json ("img_h": 32 for v3, 64 for v4)
const WORK_MAX = 1400;
const INK_FILL = 0.81, SIDE_MARGIN = 5, PAPER_LEVEL = 240, INK_DELTA = 40;
let GAP32 = 6.5, STRICT_SPACES = false, ERASE_RULES = false;   // erasing ruled lines made real crops worse (artefacts), so they are only ignored when measuring   // STRICT: drop model-emitted spaces that have no visible gap behind them   // a blank gap at least this wide (in 32 px line-height units) separates two words

function grayOf(source, sw, sh) {
  const c = document.createElement("canvas"); c.width = sw; c.height = sh;
  const t = c.getContext("2d", { willReadFrequently: true }); t.drawImage(source, 0, 0, sw, sh);
  const d = t.getImageData(0, 0, sw, sh).data, gray = new Float32Array(sw * sh);
  let sum = 0;
  for (let i = 0; i < sw * sh; i++) { gray[i] = 0.299 * d[4*i] + 0.587 * d[4*i+1] + 0.114 * d[4*i+2]; sum += gray[i]; }
  if (sum / gray.length < 127) for (let i = 0; i < gray.length; i++) gray[i] = 255 - gray[i];   // white-on-black scan
  return gray;
}

// Divides every column by a smooth estimate of its paper brightness (removes shadows and gradients).
// Mirrors htr/dataset.py::flatten_lighting.
function flattenLighting(gray, sw, sh) {
  const step = Math.max(1, Math.ceil(sh / 64)), n = Math.ceil(sh / step), k = Math.min(n - 1, Math.floor(n * 0.9));
  const colBg = new Float32Array(sw), tmp = new Float32Array(n);
  for (let x = 0; x < sw; x++) { for (let j = 0; j < n; j++) tmp[j] = gray[j * step * sw + x]; colBg[x] = tmp.slice().sort()[k]; }
  const R = Math.max(10, Math.round(sw / 12)), cum = new Float64Array(sw + 1), sm = new Float32Array(sw);
  for (let x = 0; x < sw; x++) cum[x + 1] = cum[x] + colBg[x];
  for (let x = 0; x < sw; x++) { const a = Math.max(0, x - R), b = Math.min(sw, x + R + 1); sm[x] = Math.max(1, (cum[b] - cum[a]) / (b - a)); }
  for (let y = 0; y < sh; y++) for (let x = 0; x < sw; x++) gray[y * sw + x] = Math.min(255, gray[y * sw + x] * PAPER_LEVEL / sm[x]);
}

// ------------------------------------------------------------------ one text line -> model input
// `rule` (optional) says which pixels are ruled-paper lines: they are ignored when finding the ink box and the
// gaps between words, so a ruled line crossing the crop neither shrinks the text nor hides the spaces.
function preprocessLine(source, sw, sh, rule) {
  const gray = grayOf(source, sw, sh);
  flattenLighting(gray, sw, sh);
  const isRule = (x, y) => {
    if (!rule) return false;
    const wx = Math.floor(rule.ox + x * rule.s), wy = Math.floor(rule.oy + y * rule.s);
    return wx >= 0 && wy >= 0 && wx < rule.w && wy < rule.h && rule.data[wy * rule.w + wx] === 1;
  };
  const thr = PAPER_LEVEL - INK_DELTA; let x0 = sw, x1 = -1, y0 = sh, y1 = -1;
  const col = new Uint16Array(sw);
  for (let y = 0; y < sh; y++) for (let x = 0; x < sw; x++)
    if (gray[y*sw+x] < thr && !isRule(x, y)) { col[x]++; if (x<x0) x0=x; if (x>x1) x1=x; if (y<y0) y0=y; if (y>y1) y1=y; }
  if (x1 < 0) return null;
  const cropH = Math.max(8, Math.round((y1 - y0 + 1) / INK_FILL)), top = Math.round((y0 + y1) / 2 - cropH / 2);
  const padx = Math.round(SIDE_MARGIN * cropH / 32), left = x0 - padx, cw = (x1 - x0 + 1) + 2 * padx;
  const crop = document.createElement("canvas"); crop.width = cw; crop.height = cropH;
  const c = crop.getContext("2d"), id = c.createImageData(cw, cropH);
  for (let y = 0; y < cropH; y++) for (let x = 0; x < cw; x++) {
    const sy = top + y, sx = left + x, o = 4 * (y * cw + x);
    let v = (sy >= 0 && sy < sh && sx >= 0 && sx < sw) ? gray[sy * sw + sx] : PAPER_LEVEL;   // outside the photo = paper
    if (ERASE_RULES && rule && sy >= 0 && sy < sh && sx >= 0 && sx < sw && isRule(sx, sy)) v = PAPER_LEVEL;
    id.data[o] = id.data[o+1] = id.data[o+2] = v; id.data[o+3] = 255;
  }
  c.putImageData(id, 0, 0);
  const W = Math.max(12, Math.round(cw * IMG_H / cropH));
  const out = document.createElement("canvas"); out.width = W; out.height = IMG_H;
  const o = out.getContext("2d", { willReadFrequently: true }); o.imageSmoothingQuality = "high"; o.drawImage(crop, 0, 0, W, IMG_H);
  const od = o.getImageData(0, 0, W, IMG_H).data, input = new Float32Array(IMG_H * W);
  for (let i = 0; i < IMG_H * W; i++) input[i] = (od[4*i] / 255 - 0.5) / 0.5;

  // word blobs: runs of columns with ink, merged across gaps narrower than GAP32 (in output pixels)
  const gapMin = GAP32 * cropH / 32, blobs = [];
  let bs = -1, last = -1;
  for (let x = x0; x <= x1; x++) if (col[x] >= 2) {
    if (bs >= 0 && x - last - 1 >= gapMin) { blobs.push([bs, last]); bs = -1; }
    if (bs < 0) bs = x; last = x;
  }
  if (bs >= 0) blobs.push([bs, last]);
  const k = W / cw, blobsOut = blobs.map(([a, b]) => [(a - left) * k, (b - left + 1) * k]);
  return { input, W, blobs: blobsOut, dataUrl: out.toDataURL(), region: { left, top, cw, cropH } };
}

// Script of every class: 'd' Devanagari, 'g' Gurmukhi, 'c' common (space, digits 0-9, punctuation, danda).
function scriptTable(charList) {
  return charList.map(ch => {
    const c = ch.codePointAt(0);
    if (c === 0x964 || c === 0x965) return "c";
    return c >= 0x900 && c <= 0x97f ? "d" : c >= 0xa00 && c <= 0xa7f ? "g" : "c";
  });
}

// How well each script explains the line: sum over frames of (best allowed class - logsumexp). Writing in one
// script scores much higher with that script's letters allowed (Gurmukhi and Devanagari look alike, so a model that
// has seen mostly Hindi handwriting reads Punjabi as Devanagari; this catches it).
function scriptScores(logits, T, C, sc) {
  let d = 0, g = 0;
  for (let t = 0; t < T; t++) {
    const o = t * C; let mx = -Infinity;
    for (let c = 0; c < C; c++) if (logits[o + c] > mx) mx = logits[o + c];
    let z = 0; for (let c = 0; c < C; c++) z += Math.exp(logits[o + c] - mx);
    const lse = mx + Math.log(z);
    let bd = logits[o], bg = logits[o];
    for (let c = 1; c < C; c++) { const k = sc[c - 1], v = logits[o + c]; if (k !== "g" && v > bd) bd = v; if (k !== "d" && v > bg) bg = v; }
    d += bd - lse; g += bg - lse;
  }
  return { d, g };
}

// Greedy CTC decode. `script` ('d', 'g' or null) restricts the letters allowed. Every emitted character is placed
// on the image (frame -> x), assigned to the nearest word blob, and a space is written whenever consecutive
// characters belong to different blobs.
function ctcDecode(logits, T, C, W, blobs, charList, script) {
  const sc = scriptTable(charList), ok = c => c === 0 || !script || sc[c - 1] === "c" || sc[c - 1] === script;
  const emitted = []; let prev = 0, psum = 0;
  for (let t = 0; t < T; t++) {
    let best = 0, bv = -Infinity;
    for (let c = 0; c < C; c++) { const v = logits[t * C + c]; if (v > bv && ok(c)) { bv = v; best = c; } }
    if (best !== prev && best !== 0) {
      let mx = -Infinity; for (let c = 0; c < C; c++) mx = Math.max(mx, logits[t * C + c]);
      let z = 0; for (let c = 0; c < C; c++) z += Math.exp(logits[t * C + c] - mx);
      const pr = Math.exp(bv - mx) / z; emitted.push({ ch: charList[best - 1], x: (t + 0.5) * W / T, p: pr }); psum += pr;
    }
    prev = best;
  }
  const blobOf = x => {
    let bi = 0, bd = Infinity;
    blobs.forEach(([a, b], i) => { const d = x < a ? a - x : x > b ? x - b : 0; if (d < bd) { bd = d; bi = i; } });
    return bi;
  };
  let out = "", lastBlob = -1; const words = []; let cur = "", curP = 1;
  const endWord = () => { if (cur) words.push({ text: cur, minp: curP }); cur = ""; curP = 1; };
  for (const e of emitted) {
    if (e.ch === " ") {
      if (STRICT_SPACES && blobs.length > 1) continue;   // spaces then come only from visible gaps
      if (out && !out.endsWith(" ")) out += " "; lastBlob = -1; endWord(); continue;
    }
    const bi = blobs.length ? Math.max(blobOf(e.x), lastBlob) : 0;   // never go back to an earlier word
    if (lastBlob >= 0 && bi !== lastBlob && !out.endsWith(" ")) { out += " "; endWord(); }
    out += e.ch; lastBlob = bi; cur += e.ch; curP = Math.min(curP, e.p);
  }
  endWord();
  return { text: out.trim(), words, conf: emitted.length ? psum / emitted.length : 0 };
}

// Reads one line. `res.decode(script)` re-decodes the stored scores with the letters of one script only;
// `res.scores` says which script fits best (so a page can vote and pass the winner back in).
async function recogniseSource(source, sw, sh, rule, script) {
  const pre = preprocessLine(source, sw, sh, rule);
  if (!pre) return null;
  const t0 = performance.now();
  const out = await session.run({ image: new ort.Tensor("float32", pre.input, [1, 1, IMG_H, pre.W]) });
  const [, T, C] = out.logits.dims, logits = Float32Array.from(out.logits.data);
  const scores = scriptScores(logits, T, C, scriptTable(chars));
  const best = scores.d >= scores.g ? "d" : "g";
  const decode = sc => ctcDecode(logits, T, C, pre.W, pre.blobs, chars, sc);
  const raw = decode(null), r = decode(script || best);
  return { text: r.text, words: r.words, rawText: raw.text, conf: r.conf, scores, script: best, decode, ms: performance.now() - t0, dataUrl: pre.dataUrl };
}

// ------------------------------------------------------------------ page -> lines
function boxBlurGray(gray, w, h, r) {   // mean filter via an integral image
  const W = w + 1, ii = new Float64Array(W * (h + 1));
  for (let y = 0; y < h; y++) { let row = 0; for (let x = 0; x < w; x++) { row += gray[y*w+x]; ii[(y+1)*W + x+1] = ii[y*W + x+1] + row; } }
  const out = new Float32Array(w * h);
  for (let y = 0; y < h; y++) {
    const y0 = Math.max(0, y - r), y1 = Math.min(h, y + r + 1);
    for (let x = 0; x < w; x++) {
      const x0 = Math.max(0, x - r), x1 = Math.min(w, x + r + 1);
      out[y*w+x] = (ii[y1*W+x1] - ii[y0*W+x1] - ii[y1*W+x0] + ii[y0*W+x0]) / ((y1 - y0) * (x1 - x0));
    }
  }
  return out;
}

function inkMask(gray, w, h) {   // locally adaptive threshold: robust to shadows
  const mean = boxBlurGray(gray, w, h, Math.max(8, Math.round(Math.min(w, h) / 50)));
  const ink = new Uint8Array(w * h);
  for (let i = 0; i < w * h; i++) ink[i] = (gray[i] < mean[i] * 0.86 && gray[i] < mean[i] - 10) ? 1 : 0;
  return ink;
}

// Page tilt in degrees: the angle that makes the row-sum profile of the ink sharpest (ruled lines and text
// baselines then line up). Positive = rotate the image clockwise by this much to straighten it.
function estimateSkew(ink, w, h) {
  const pts = [], st = Math.max(1, Math.floor(Math.sqrt(w * h / 90000)));
  for (let y = 0; y < h; y += st) for (let x = 0; x < w; x += st) if (ink[y*w+x]) pts.push(x, y);
  const n = pts.length / 2; if (n < 400) return 0;
  const nb = h + 2 * w + 16, hist = new Float32Array(nb);
  const score = deg => {
    const th = deg * Math.PI / 180, s = Math.sin(th), c = Math.cos(th); hist.fill(0);
    for (let i = 0; i < n; i++) hist[(pts[2*i+1] * c + pts[2*i] * s + w) | 0]++;
    let sc = 0; for (let i = 0; i < nb; i++) sc += hist[i] * hist[i]; return sc;
  };
  let best = 0, bs = -1;
  for (let a = -6; a <= 6.0001; a += 0.25) { const v = score(a); if (v > bs) { bs = v; best = a; } }
  for (let a = best - 0.25; a <= best + 0.2501; a += 0.05) { const v = score(a); if (v > bs) { bs = v; best = a; } }
  return best;
}

function rotateImage(img, ow, oh, deg, fill) {
  const c = document.createElement("canvas"); c.width = ow; c.height = oh;
  const t = c.getContext("2d"); t.fillStyle = `rgb(${fill},${fill},${fill})`; t.fillRect(0, 0, ow, oh);
  t.translate(ow / 2, oh / 2); t.rotate(deg * Math.PI / 180); t.drawImage(img, -ow / 2, -oh / 2, ow, oh);
  return c;
}

// Ruled-paper lines at ANY slope (photos of notebooks are rarely straight-on, so the lines are not parallel):
// a ruled line is a long, thin connected stroke. Label connected ink components; a component at least 25% of the
// page wide whose columns are only a few pixels thick is a ruled line. Where writing touches it, those columns are
// thicker and are kept (only the thin columns are removed). Returns a mask (1 = ruled line, widened vertically to
// cover the blurred edge) or null when there are no ruled lines (at least 2, or one spanning 60% of the width).
function findRules(ink0, w, h) {
  const n = w * h, DX = 5, ink = new Uint8Array(n);   // close gaps up to 2*DX px so dotted ruled lines count as lines
  for (let y = 0; y < h; y++) { const o = y * w; let last = -1e9; for (let x = 0; x < w; x++) if (ink0[o + x]) { for (let k = Math.max(last + 1, x - DX); k <= Math.min(w - 1, x + DX); k++) ink[o + k] = 1; last = Math.min(w - 1, x + DX); } }
  const lab = new Int32Array(n), stack = new Int32Array(n), comps = [];
  for (let i = 0; i < n; i++) {
    if (!ink[i] || lab[i]) continue;
    const id = comps.length + 1; let sp = 0, minx = w, maxx = 0, area = 0;
    stack[sp++] = i; lab[i] = id;
    while (sp) {
      const q = stack[--sp], y = (q / w) | 0, x = q - y * w; area++;
      if (x < minx) minx = x; if (x > maxx) maxx = x;
      for (let dy = -1; dy <= 1; dy++) { const yy = y + dy; if (yy < 0 || yy >= h) continue;
        for (let dx = -1; dx <= 1; dx++) { const xx = x + dx; if (xx < 0 || xx >= w) continue;
          const r = yy * w + xx; if (ink[r] && !lab[r]) { lab[r] = id; stack[sp++] = r; } } }
    }
    comps.push({ minx, maxx, area, cols: null });
  }
  const cand = new Map();
  comps.forEach((c, k) => { if (c.maxx - c.minx + 1 >= 0.25 * w && c.area >= 0.25 * w) { c.cols = new Uint16Array(w); cand.set(k + 1, c); } });
  if (!cand.size) return null;
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) { const l = lab[y*w+x]; if (l && cand.has(l)) cand.get(l).cols[x]++; }
  const rule = new Uint8Array(n), R = Math.max(2, Math.round(h / 400)); let lines = 0, longest = 0;
  for (const [id, c] of cand) {
    const v = []; for (let x = c.minx; x <= c.maxx; x++) if (c.cols[x]) v.push(c.cols[x]);
    v.sort((p, q) => p - q); const m = v[Math.floor(v.length / 2)];
    if (m > Math.max(6, 0.009 * h)) continue;                 // thick everywhere: writing, not a ruled line
    c.thr = 1.6 * m + 2; lines++; longest = Math.max(longest, c.maxx - c.minx + 1);
  }
  if (lines < 2 && !(lines === 1 && longest >= 0.6 * w)) return null;
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const l = lab[y*w+x]; if (!l) continue; const c = cand.get(l);
    if (c && c.thr && c.cols[x] <= c.thr) for (let yy = Math.max(0, y - R); yy <= Math.min(h - 1, y + R); yy++) rule[yy*w+x] = 1;
  }
  return rule;
}

// Finds text lines with a horizontal ink-projection profile. Returns { boxes, rule } in the coordinates of `gray`.
function segmentPage(gray, w, h) {
  const ink = inkMask(gray, w, h);
  const rule = findRules(ink, w, h);
  if (rule) for (let i = 0; i < w * h; i++) if (rule[i]) ink[i] = 0;
  const prof = new Float32Array(h);
  for (let y = 0; y < h; y++) { let c = 0; for (let x = 0; x < w; x++) c += ink[y*w+x]; prof[y] = c; }
  const sm = new Float32Array(h);
  for (let y = 0; y < h; y++) { let s = 0, n = 0; for (let k = -2; k <= 2; k++) { const yy = y + k; if (yy >= 0 && yy < h) { s += prof[yy]; n++; } } sm[y] = s / n; }
  const sorted = Float32Array.from(sm).sort(), peak = sorted[Math.min(h - 1, Math.floor(h * 0.97))];
  const thr = Math.max(3, peak * 0.18);

  let bands = [], start = -1, gap = 0;
  for (let y = 0; y <= h; y++) {
    const on = y < h && sm[y] > thr;
    if (on) { if (start < 0) start = y; gap = 0; }
    else if (start >= 0) { gap++; if (gap > 3 || y === h) { bands.push([start, y - gap]); start = -1; gap = 0; } }
  }
  const inkIn = (y0, y1) => { let s = 0; for (let y = y0; y <= y1; y++) s += prof[y]; return s; };
  bands = bands.filter(([a, b]) => b - a + 1 >= 10 && inkIn(a, b) >= 30);

  if (bands.length >= 3) {               // split bands that swallowed two touching lines
    const hs = bands.map(([a, b]) => b - a + 1).sort((p, q) => p - q), med = hs[Math.floor(hs.length / 2)];
    const work = [...bands]; bands = [];
    while (work.length) {
      const [a, b] = work.shift(), bh = b - a + 1;
      if (bh > 1.8 * med) {
        let best = -1, bv = Infinity, top = 0;
        for (let y = a; y <= b; y++) top = Math.max(top, sm[y]);
        for (let y = Math.round(a + 0.3 * bh); y <= Math.round(b - 0.3 * bh); y++) if (sm[y] < bv) { bv = sm[y]; best = y; }
        if (best > 0 && bv < 0.6 * top) { work.unshift([best + 1, b]); work.unshift([a, best - 1]); continue; }
      }
      bands.push([a, b]);
    }
  }

  const boxes = [];
  bands.forEach(([a, b], i) => {
    const bh = b - a + 1;
    const prevEnd = i > 0 ? bands[i-1][1] : -1, nextStart = i < bands.length - 1 ? bands[i+1][0] : h;
    const top = Math.max(a - Math.round(0.3 * bh), Math.floor((prevEnd + a) / 2) + (i > 0 ? 0 : -1e9) , 0);
    const bot = Math.min(b + Math.round(0.25 * bh), i < bands.length - 1 ? Math.ceil((b + nextStart) / 2) : h - 1);
    const col = new Float32Array(w);
    for (let y = a; y <= b; y++) for (let x = 0; x < w; x++) col[x] += ink[y*w+x];
    const dense = x => { let s = 0; for (let k = 0; k < 6 && x + k < w; k++) s += col[x + k]; return s >= 4; };
    let x0 = 0, x1 = w - 1;
    while (x0 < w - 1 && !(col[x0] > 0 && dense(x0))) x0++;
    while (x1 > 0 && !(col[x1] > 0 && dense(Math.max(0, x1 - 5)))) x1--;
    const padx = Math.round(0.5 * bh);
    if (x1 > x0) boxes.push({ x0: Math.max(0, x0 - padx), x1: Math.min(w - 1, x1 + padx), y0: top, y1: bot, text0: x0, text1: x1, band: [a, b] });
  });
  return { boxes, rule };
}
function segmentLines(gray, w, h) { return segmentPage(gray, w, h).boxes; }   // kept for older callers

// Straighten a page photo and split it into lines. Returns the (straightened) source to crop from, the work
// scale, the boxes in work coordinates, and the ruled-line mask.
function layoutPage(img) {
  const ow = img.naturalWidth || img.width, oh = img.naturalHeight || img.height;
  const scale = Math.min(1, WORK_MAX / Math.max(ow, oh));
  const ww = Math.round(ow * scale), wh = Math.round(oh * scale);
  let gray = grayOf(img, ww, wh), src = img, theta = 0;
  theta = estimateSkew(inkMask(gray, ww, wh), ww, wh);
  if (Math.abs(theta) >= 0.3) {
    const med = Float32Array.from(gray).sort()[Math.floor(gray.length * 0.5)];
    src = rotateImage(img, ow, oh, theta, Math.round(med));
    gray = grayOf(src, ww, wh);
  } else theta = 0;
  const seg = segmentPage(gray, ww, wh);
  return { src, ow, oh, scale, ww, wh, theta, boxes: seg.boxes, rule: seg.rule };
}

// Crop one line from the straightened page at full resolution, plus the info preprocessLine needs.
function cropLine(layout, b) {
  const { src, scale, rule, ww, wh } = layout;
  const sx = Math.round(b.x0 / scale), sy = Math.round(b.y0 / scale);
  const sw = Math.max(8, Math.round((b.x1 - b.x0 + 1) / scale)), sh = Math.max(8, Math.round((b.y1 - b.y0 + 1) / scale));
  const crop = document.createElement("canvas"); crop.width = sw; crop.height = sh;
  crop.getContext("2d").drawImage(src, sx, sy, sw, sh, 0, 0, sw, sh);
  return { crop, sw, sh, rule: rule ? { data: rule, w: ww, h: wh, ox: sx * scale, oy: sy * scale, s: scale } : null };
}

// A line is junk (a dotted ruled line, a smudge, a fragment) when what was read is not made of letters: no letters,
// mostly digits/punctuation, or one character repeated many times.
function looksLikeJunk(text) {
  const t = text.replace(/\s/g, ""); if (!t) return true;
  const letters = [...t].filter(c => { const k = c.codePointAt(0); return (k >= 0x904 && k <= 0x939) || (k >= 0x958 && k <= 0x961) || (k >= 0xa05 && k <= 0xa39) || (k >= 0xa59 && k <= 0xa5e); }).length;
  return letters < 0.5 * [...t].length || /(.)\1{4,}/u.test(t);
}
