// Čitanje s usana: ekstrakcija obilježja usana, vizuelna detekcija govora,
// klasifikacija vizema i prepoznavanje riječi (DTW + povezano prepoznavanje).

import { d3, polyArea2D, IDX, avg2 } from './face.js?v=4';

export const FEATURE_NAMES = [
  'otvor_unutra', 'otvor_vani', 'sirina_vani', 'sirina_unutra', 'otvor_lijevo', 'otvor_desno',
  'gornja_usna', 'donja_usna', 'povrsina', 'vilica',
  'jawOpen', 'mouthClose', 'mouthFunnel', 'mouthPucker', 'mouthSmile', 'mouthStretch',
  'mouthRollLower', 'mouthRollUpper', 'mouthShrugLower', 'mouthShrugUpper', 'mouthPress',
  'mouthLowerDown', 'mouthUpperUp', 'mouthFrown', 'mouthDimple', 'mouthSide',
];
export const NF = FEATURE_NAMES.length;

// Obilježja usana jednog frejma, normalizovana razmakom očiju (neovisno o udaljenosti od kamere)
export function lipFeatures(lm, bs, W, H) {
  const P = (i) => lm[i];
  const iod = d3(P(33), P(263), W, H) || 1;
  const n = (a, b) => d3(P(a), P(b), W, H) / iod;
  const area = polyArea2D(lm, IDX.lipsInner, W, H) / (iod * iod);
  const f = new Float32Array(NF);
  f[0] = n(13, 14); f[1] = n(0, 17); f[2] = n(61, 291); f[3] = n(78, 308);
  f[4] = n(82, 87); f[5] = n(312, 317); f[6] = n(0, 13); f[7] = n(14, 17);
  f[8] = area; f[9] = n(1, 152);
  f[10] = bs.jawOpen || 0; f[11] = bs.mouthClose || 0; f[12] = bs.mouthFunnel || 0;
  f[13] = bs.mouthPucker || 0; f[14] = avg2(bs, 'mouthSmile'); f[15] = avg2(bs, 'mouthStretch');
  f[16] = bs.mouthRollLower || 0; f[17] = bs.mouthRollUpper || 0; f[18] = bs.mouthShrugLower || 0;
  f[19] = bs.mouthShrugUpper || 0; f[20] = avg2(bs, 'mouthPress'); f[21] = avg2(bs, 'mouthLowerDown');
  f[22] = avg2(bs, 'mouthUpperUp'); f[23] = avg2(bs, 'mouthFrown'); f[24] = avg2(bs, 'mouthDimple');
  f[25] = (bs.mouthLeft || 0) - (bs.mouthRight || 0);
  return f;
}

// Oblik usana: 40 tačaka (vanjska + unutrašnja kontura) u koordinatama poravnatim s licem:
// ishodište ispod nosa (stabilna tačka), osa x duž linije očiju, jedinica = razmak očiju.
// Tako spuštanje vilice, isturanje i razvlačenje usana ostaju vidljivi, a pomjeranje glave ne.
export const SHAPE_PTS = [...IDX.lipsOuter, ...IDX.lipsInner];
export function lipShape(lm, W, H) {
  const L = lm[33], R = lm[263], O = lm[2];
  const ex = (R.x - L.x) * W, ey = (R.y - L.y) * H;
  const iod = Math.hypot(ex, ey) || 1, ux = ex / iod, uy = ey / iod;
  const ox = O.x * W, oy = O.y * H;
  const f = new Float32Array(SHAPE_PTS.length * 2);
  SHAPE_PTS.forEach((i, k) => {
    const dx = lm[i].x * W - ox, dy = lm[i].y * H - oy;
    f[2 * k] = (dx * ux + dy * uy) / iod;
    f[2 * k + 1] = (-dx * uy + dy * ux) / iod;
  });
  return f;
}

// Izgled usta (zubi, jezik, tamna šupljina): niske frekvencije 2D DCT-a sivog isječka usta.
// Klasična metoda iz audio-vizuelnog prepoznavanja govora; ne treba trening ni model.
// Ulaz: 88x88 sivi isječak poravnat s licem, usta u centru (isti kao za AI model).
const DCT_W = 16, DCT_H = 12, DCT_K = 45;
const ZZ = (() => {
  const o = [];
  for (let s = 1; o.length < DCT_K; s++) for (let v = 0; v <= s; v++) { const u = s - v; if (u < DCT_W && v < DCT_H && o.length < DCT_K) o.push([u, v]); }
  return o;
})();
const COS = (n, N) => Array.from({ length: N }, (_, x) => Math.cos(((2 * x + 1) * n * Math.PI) / (2 * N)));
const CU = Array.from({ length: DCT_W }, (_, u) => COS(u, DCT_W)), CV = Array.from({ length: DCT_H }, (_, v) => COS(v, DCT_H));
export const NA = DCT_K;
// Puni vektor za prepoznavanje riječi: geometrija + mišići usta (26) i izgled usta (45).
// Izmjereno na stvarnom govoru (GRID s1, 22 riječi u rečenicama): 3 primjera 49% -> 65%, 5: 59% -> 76%, 8: 67% -> 81%.
export const NREC = NF + NA;
export const REC_WEIGHTS = Array.from({ length: NREC }, (_, i) => (i < NF ? 1 : Math.sqrt(NF / NA)));
export function recFeatures(geo, gray) {
  const f = new Float32Array(NREC);
  f.set(geo, 0);
  if (gray) f.set(mouthAppearance(gray), NF);
  return f;
}
export function mouthAppearance(g, S = 88) {
  // regija 64x48 oko centra -> 16x12 (prosjek blokova 4x4)
  const x0 = (S >> 1) - 32, y0 = (S >> 1) - 24;
  const b = new Float32Array(DCT_W * DCT_H);
  for (let y = 0; y < DCT_H; y++) for (let x = 0; x < DCT_W; x++) {
    let s = 0;
    for (let yy = 0; yy < 4; yy++) { const r = (y0 + y * 4 + yy) * S + x0 + x * 4; s += g[r] + g[r + 1] + g[r + 2] + g[r + 3]; }
    b[y * DCT_W + x] = s / 16;
  }
  // neovisno o osvjetljenju: oduzmi srednju vrijednost, podijeli kontrastom
  let m = 0; for (const v of b) m += v; m /= b.length;
  let sd = 0; for (const v of b) sd += (v - m) ** 2; sd = Math.sqrt(sd / b.length) || 1;
  for (let i = 0; i < b.length; i++) b[i] = (b[i] - m) / sd;
  const f = new Float32Array(DCT_K);
  ZZ.forEach(([u, v], k) => {
    let s = 0;
    for (let y = 0; y < DCT_H; y++) { const cv = CV[v][y]; for (let x = 0; x < DCT_W; x++) s += b[y * DCT_W + x] * CU[u][x] * cv; }
    f[k] = s / Math.sqrt(DCT_W * DCT_H);
  });
  return f;
}

// Fiksne skale za mjerenje pokreta usana (približna tipična amplituda obilježja)
const MOTION_DIMS = [0, 2, 4, 5, 8, 10, 11, 12, 13, 14, 16, 20];
const MOTION_SCALE = [0.12, 0.12, 0.12, 0.12, 0.03, 0.3, 0.3, 0.3, 0.3, 0.3, 0.3, 0.3];

// ---------------------------------------------------------------------------
// Vizuelna detekcija govora (VAD) + segmentacija iskaza
export class MouthActivity {
  constructor(opts = {}) {
    this.pauseMs = opts.pauseMs ?? 380;      // tišina koja zatvara iskaz
    this.sensitivity = opts.sensitivity ?? 1; // veće = osjetljivije
    this.preRollMs = 160;
    this.postRollMs = 120;
    this.minMs = 180;
    this.maxMs = 6000;
    this.buf = [];        // {t, f}
    this.prev = null;
    this.energy = 0;
    this.floor = 0.4;
    this.speaking = false;
    this.above = 0;
    this.lastActive = 0;
    this.segStart = 0;
    this.onSegment = null;
    this.onState = null;
  }
  get threshold() { return (this.floor * 3 + 0.18) / this.sensitivity; }
  reset() { this.buf = []; this.prev = null; this.speaking = false; this.above = 0; }

  // f = obilježja za detekciju pokreta; rf (opcionalno) = puni vektor koji se čuva za prepoznavanje
  push(t, f, rf) {
    this.buf.push({ t, f: rf || f });
    while (this.buf.length && t - this.buf[0].t > this.maxMs + 1500) this.buf.shift();
    if (this.prev) {
      const dt = Math.max(1, t - this.prev.t) / 1000;
      let m = 0;
      for (let k = 0; k < MOTION_DIMS.length; k++) {
        const i = MOTION_DIMS[k];
        m += Math.abs(f[i] - this.prev.f[i]) / MOTION_SCALE[k];
      }
      m = m / MOTION_DIMS.length / dt; // normalizovane jedinice u sekundi
      const a = Math.min(1, dt * 12);
      this.energy += (m - this.energy) * a;
      // praćenje "poda" šuma: brzo dolje, sporo gore
      if (this.energy < this.floor) this.floor += (this.energy - this.floor) * Math.min(1, dt * 3);
      else if (!this.speaking) this.floor += (this.energy - this.floor) * Math.min(1, dt * 0.08);
    }
    this.prev = { t, f };
    const thr = this.threshold;
    if (!this.speaking) {
      this.above = this.energy > thr ? this.above + 1 : 0;
      if (this.above >= 2) {
        this.speaking = true;
        this.segStart = t - this.preRollMs;
        this.lastActive = t;
        this.onState?.(true, t);
      }
    } else {
      if (this.energy > thr * 0.65) this.lastActive = t;
      const tooLong = t - this.segStart > this.maxMs;
      if (t - this.lastActive > this.pauseMs || tooLong) {
        this.speaking = false;
        this.above = 0;
        const t1 = this.lastActive + this.postRollMs;
        this.onState?.(false, t);
        if (t1 - this.segStart >= this.minMs) {
          const frames = this.buf.filter((b) => b.t >= this.segStart && b.t <= t1);
          if (frames.length >= 5) this.onSegment?.({ t0: this.segStart, t1, frames });
        }
      }
    }
    return this.speaking;
  }
}

// Ravnomjerno preuzorkovanje sekvence na fiksni fps (DTW je tada neovisan o fps kamere)
export function resample(frames, fps = 30) {
  if (!frames.length) return [];
  const t0 = frames[0].t, t1 = frames[frames.length - 1].t;
  const n = Math.max(2, Math.round((t1 - t0) / (1000 / fps)) + 1);
  const out = [];
  let j = 0;
  for (let k = 0; k < n; k++) {
    const t = t0 + (k * (t1 - t0)) / (n - 1);
    while (j < frames.length - 2 && frames[j + 1].t < t) j++;
    const a = frames[j], b = frames[Math.min(j + 1, frames.length - 1)];
    const u = b.t > a.t ? Math.min(1, Math.max(0, (t - a.t) / (b.t - a.t))) : 0;
    const f = new Float32Array(a.f.length);
    for (let i = 0; i < f.length; i++) f[i] = a.f[i] + (b.f[i] - a.f[i]) * u;
    out.push(f);
  }
  return out;
}

// ---------------------------------------------------------------------------
// Vizemi (vidljivi oblici usta). Radi bez treninga, iz blendshape signala i geometrije.
export const VISEMES = {
  sil: { label: '·', name: 'tišina' },
  A: { label: 'A', name: 'otvorena usta (a)' },
  E: { label: 'E/I', name: 'razvučena usta (e, i)' },
  O: { label: 'O', name: 'zaobljena (o)' },
  U: { label: 'U/V', name: 'naprćena (u, v, w)' },
  M: { label: 'M/B/P', name: 'zatvorene usne' },
  F: { label: 'F/V', name: 'donja usna na zubima' },
  S: { label: 'S/Z/C', name: 'zubi skoro zatvoreni' },
  T: { label: 'T/D/N/L', name: 'srednji suglasnici' },
  K: { label: 'K/G/H', name: 'zadnji suglasnici' },
  Š: { label: 'Š/Ž/Č', name: 'isturene usne, poluotvoreno' },
};

export function classifyViseme(f, rest, speaking) {
  // otvor: apsolutni razmak unutrašnjih usana / razmak očiju (zatvorene usne ≈ 0–0.02)
  const open = f[0];
  const jaw = f[10], close = f[11], funnel = f[12], pucker = f[13];
  // razvučenost mjerena u odnosu na mirovanje (svako ima drugačija usta)
  const spread = f[14] * 0.6 + f[15] + (rest ? (f[2] - rest[2]) * 2 : 0);
  const rollLo = f[16], press = f[20];
  if (!speaking) return 'sil';
  if (open < 0.018 || (open < 0.035 && (close > 0.2 || press > 0.25))) return 'M';
  if (rollLo > 0.35 && open < 0.09) return 'F';
  if (pucker > 0.45 && open < 0.08) return 'U';
  if (funnel > 0.3 && pucker > 0.2 && open < 0.16) return 'Š';
  if ((funnel > 0.25 || pucker > 0.4) && open >= 0.08) return 'O';
  if (open > 0.2 || jaw > 0.42) return 'A';
  if (spread > 0.28 && open < 0.13) return open < 0.05 ? 'S' : 'E';
  if (open < 0.05) return 'S';
  if (jaw > 0.25 && open < 0.12) return 'K';
  return 'T';
}

// ---------------------------------------------------------------------------
// Prepoznavač riječi: few-shot, korisnik snima svoje primjere; DTW nad standardizovanim
// obilježjima + brzinama promjene. Za duže iskaze: povezano prepoznavanje više riječi (one-pass DP).
export class LipRecognizer {
  constructor(opts = {}) {
    this.weights = opts.weights || null; // težina po dimenziji (grupe obilježja jednako važne)
    this.templates = []; // {id, word, seq: Float32Array[] (sirova, 30fps)}
    this.mean = null; this.std = null;
    this.prepared = [];
    this.rejectDist = Infinity;
    this.wordPenalty = 2;
    this.dirty = true;
  }
  get words() { return [...new Set(this.templates.map((t) => t.word))]; }
  add(word, seq) {
    const id = Date.now().toString(36) + Math.random().toString(36).slice(2, 6);
    this.templates.push({ id, word, seq });
    this.dirty = true;
    return id;
  }
  remove(id) { this.templates = this.templates.filter((t) => t.id !== id); this.dirty = true; }
  removeWord(w) { this.templates = this.templates.filter((t) => t.word !== w); this.dirty = true; }

  toJSON() {
    return { v: 2, nf: this.nf, templates: this.templates.map((t) => ({ id: t.id, word: t.word, seq: t.seq.map((f) => Array.from(f, (x) => +x.toFixed(4))) })) };
  }
  load(o) {
    if (!o || (this.expectNf && o.nf !== this.expectNf)) throw new Error('Rječnik je iz starije verzije programa — snimi riječi ponovo');
    this.templates = o.templates.map((t) => ({ id: t.id, word: t.word, seq: t.seq.map((a) => Float32Array.from(a)) }));
    this.dirty = true;
  }

  get nf() { return this.templates[0]?.seq[0]?.length || this.expectNf || NF; }

  _stats() {
    const all = this.templates.flatMap((t) => t.seq);
    const NF = this.nf;
    const mean = new Float32Array(NF), std = new Float32Array(NF);
    if (!all.length) { std.fill(1); return { mean, std }; }
    for (const f of all) for (let i = 0; i < NF; i++) mean[i] += f[i];
    for (let i = 0; i < NF; i++) mean[i] /= all.length;
    for (const f of all) for (let i = 0; i < NF; i++) std[i] += (f[i] - mean[i]) ** 2;
    let s = 0;
    for (let i = 0; i < NF; i++) { std[i] = Math.sqrt(std[i] / all.length); s += std[i]; }
    // pod za std: dimenzije koje se skoro ne mijenjaju ne smiju dominirati šumom
    for (let i = 0; i < NF; i++) std[i] = Math.max(std[i], 0.02, (s / NF) * 0.25);
    // težine: std se dijeli težinom (veća težina = dimenzija više utiče na udaljenost)
    if (this.weights) for (let i = 0; i < NF; i++) std[i] /= this.weights[i] || 1;
    return { mean, std };
  }

  // standardizacija + izglađivanje + delta obilježja
  prep(seq) {
    const NF = this.nf;
    const n = seq.length, D = NF * 2;
    const z = seq.map((f) => { const o = new Float32Array(NF); for (let i = 0; i < NF; i++) o[i] = (f[i] - this.mean[i]) / this.std[i]; return o; });
    const sm = z.map((_, t) => {
      const a = z[Math.max(0, t - 1)], b = z[t], c = z[Math.min(n - 1, t + 1)];
      const o = new Float32Array(NF); for (let i = 0; i < NF; i++) o[i] = 0.25 * a[i] + 0.5 * b[i] + 0.25 * c[i]; return o;
    });
    return sm.map((_, t) => {
      const a = sm[Math.max(0, t - 2)], c = sm[Math.min(n - 1, t + 2)];
      const o = new Float32Array(D);
      for (let i = 0; i < NF; i++) { o[i] = sm[t][i]; o[NF + i] = (c[i] - a[i]) * 0.9; }
      return o;
    });
  }

  build() {
    if (!this.dirty) return;
    const { mean, std } = this._stats();
    this.mean = mean; this.std = std;
    this.prepared = this.templates.map((t) => ({ id: t.id, word: t.word, x: this.prep(t.seq) }));
    // prag odbacivanja: iz udaljenosti najbližeg primjera iste riječi (leave-one-out)
    const intra = [];
    for (const a of this.prepared) {
      let best = Infinity;
      for (const b of this.prepared) if (b !== a && b.word === a.word) best = Math.min(best, dtw(a.x, b.x));
      if (best < Infinity) intra.push(best);
    }
    intra.sort((a, b) => a - b);
    const med = intra.length ? intra[Math.floor(intra.length / 2)] : 3;
    this.typical = med;
    this.rejectDist = med * 2.1 + 0.4;
    this.wordPenalty = med * 0.6 + 0.5;
    this.dirty = false;
  }

  // Izolovana riječ: vraća rangiranu listu [{word, dist, conf}]
  rank(seq, exclude = null) {
    this.build();
    if (!this.prepared.length) return [];
    const x = this.prep(seq);
    const per = {};
    for (const t of this.prepared) {
      if (t.id === exclude) continue;
      const d = dtw(x, t.x);
      (per[t.word] ||= []).push(d);
    }
    const res = Object.entries(per).map(([word, ds]) => {
      ds.sort((a, b) => a - b);
      const dist = ds.length > 1 ? ds[0] * 0.7 + ds[1] * 0.3 : ds[0];
      return { word, dist };
    }).sort((a, b) => a.dist - b.dist);
    const tau = Math.max(0.15, (this.typical || 1) * 0.35);
    let z = 0;
    for (const r of res) { r.w = Math.exp(-(r.dist - res[0].dist) / tau); z += r.w; }
    for (const r of res) { r.conf = r.w / z; delete r.w; }
    const fit = Math.max(0, Math.min(1, 1 - (res[0].dist - this.typical) / (this.rejectDist - this.typical + 1e-6)));
    for (const r of res) r.conf *= res[0].dist > this.rejectDist ? 0.35 : 0.5 + 0.5 * fit;
    return res;
  }

  // Prepoznavanje: jedna riječ ili niz riječi (za duže iskaze)
  recognize(seq) {
    this.build();
    if (!this.prepared.length) return { words: [], ranked: [] };
    const ranked = this.rank(seq);
    const lens = this.prepared.map((t) => t.x.length).sort((a, b) => a - b);
    const medLen = lens[Math.floor(lens.length / 2)];
    const best = ranked[0];
    const rejected = best.dist > this.rejectDist;
    if (seq.length > medLen * 1.7 && this.words.length > 1) {
      const multi = this.connected(seq);
      if (multi.length > 1) return { words: multi, ranked, multi: true };
    }
    return { words: rejected ? [{ word: '?', conf: 0 }] : [{ word: best.word, conf: best.conf }], ranked, rejected };
  }

  // One-pass DP (Vintsyuk/Ney) kroz sve šablone, sa kaznom za umetanje riječi
  connected(seq) {
    const x = this.prep(seq);
    const T = x.length, K = this.prepared.length;
    const tpl = this.prepared.map((t) => t.x);
    let D = tpl.map((t) => new Float64Array(t.length).fill(Infinity));
    let B = tpl.map((t) => new Int32Array(t.length).fill(-1)); // historija (čvor)
    let S = tpl.map((t) => new Int32Array(t.length).fill(0));  // početak trenutne riječi
    const nodes = []; // {k, t0, t1, cost, prev}
    for (let k = 0; k < K; k++) { D[k][0] = dist(x[0], tpl[k][0]); B[k][0] = -1; S[k][0] = 0; }
    const stay = 0.15;
    for (let t = 1; t < T; t++) {
      // najbolji završetak riječi u t-1
      let bk = -1, bv = Infinity;
      for (let k = 0; k < K; k++) { const L = tpl[k].length; if (D[k][L - 1] < bv) { bv = D[k][L - 1]; bk = k; } }
      let nodeId = -1;
      if (bk >= 0 && bv < Infinity) {
        const L = tpl[bk].length;
        nodes.push({ k: bk, t0: S[bk][L - 1], t1: t - 1, cost: bv, prev: B[bk][L - 1] });
        nodeId = nodes.length - 1;
      }
      const nD = tpl.map((tp) => new Float64Array(tp.length).fill(Infinity));
      const nB = tpl.map((tp) => new Int32Array(tp.length).fill(-1));
      const nS = tpl.map((tp) => new Int32Array(tp.length).fill(0));
      for (let k = 0; k < K; k++) {
        const tp = tpl[k], d = D[k], L = tp.length;
        for (let j = 0; j < L; j++) {
          let v = d[j] + stay, from = j;
          if (j >= 1 && d[j - 1] < v) { v = d[j - 1]; from = j - 1; }
          if (j >= 2 && d[j - 2] + stay < v) { v = d[j - 2] + stay; from = j - 2; }
          let bb = B[k][from], ss = S[k][from];
          if (j === 0 && nodeId >= 0 && bv + this.wordPenalty < v) { v = bv + this.wordPenalty; bb = nodeId; ss = t; }
          if (v === Infinity) continue;
          nD[k][j] = v + dist(x[t], tp[j]);
          nB[k][j] = bb; nS[k][j] = ss;
        }
      }
      D = nD; B = nB; S = nS;
    }
    let bk = -1, bv = Infinity;
    for (let k = 0; k < K; k++) { const L = tpl[k].length; if (D[k][L - 1] < bv) { bv = D[k][L - 1]; bk = k; } }
    if (bk < 0) return [];
    const out = [];
    const L = tpl[bk].length;
    out.push({ k: bk, t0: S[bk][L - 1], t1: T - 1, cost: bv });
    let p = B[bk][L - 1];
    while (p >= 0) { out.push(nodes[p]); p = nodes[p].prev; }
    out.reverse();
    // trošak po riječi i pouzdanost
    let prevCost = 0;
    return out.map((o) => {
      const frames = o.t1 - o.t0 + 1;
      const c = (o.cost - prevCost) / Math.max(1, frames);
      prevCost = o.cost + this.wordPenalty;
      const conf = Math.max(0.05, Math.min(0.95, 1 - (c * 2 - (this.typical || 1)) / ((this.rejectDist || 3) * 1.5)));
      return { word: this.prepared[o.k].word, conf, t0: o.t0, t1: o.t1 };
    });
  }

  // Leave-one-out procjena tačnosti
  evaluate() {
    this.build();
    let ok = 0, n = 0;
    const confusion = {};
    for (const t of this.prepared) {
      const others = this.prepared.filter((o) => o.word === t.word && o !== t).length;
      if (!others) continue;
      const src = this.templates.find((x) => x.id === t.id);
      const r = this.rank(src.seq, t.id);
      const guess = r[0]?.word;
      n++;
      if (guess === t.word) ok++;
      else (confusion[t.word] ||= {})[guess] = ((confusion[t.word] || {})[guess] || 0) + 1;
    }
    return { n, ok, acc: n ? ok / n : null, confusion };
  }
}

function dist(a, b) {
  let s = 0;
  for (let i = 0; i < a.length; i++) { const d = a[i] - b[i]; s += d * d; }
  return Math.sqrt(s / a.length) ;
}

// DTW sa Sakoe-Chiba pojasom, normalizovan dužinom puta
export function dtw(a, b) {
  const n = a.length, m = b.length;
  const w = Math.max(Math.abs(n - m) + 2, Math.ceil(Math.max(n, m) * 0.3));
  let prev = new Float64Array(m + 1).fill(Infinity), cur = new Float64Array(m + 1);
  let pl = new Int32Array(m + 1), cl = new Int32Array(m + 1);
  prev[0] = 0;
  for (let i = 1; i <= n; i++) {
    cur.fill(Infinity); cur[0] = Infinity;
    const jc = Math.round((i * m) / n);
    const j0 = Math.max(1, jc - w), j1 = Math.min(m, jc + w);
    for (let j = j0; j <= j1; j++) {
      const c = dist(a[i - 1], b[j - 1]);
      let v = prev[j - 1], l = pl[j - 1];
      if (prev[j] < v) { v = prev[j]; l = pl[j]; }
      if (cur[j - 1] < v) { v = cur[j - 1]; l = cl[j - 1]; }
      cur[j] = v + c; cl[j] = l + 1;
    }
    [prev, cur] = [cur, prev]; [pl, cl] = [cl, pl];
  }
  return prev[m] === Infinity ? Infinity : prev[m] / pl[m];
}
