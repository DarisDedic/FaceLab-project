// Istrenirani engleski čitač s usana (LRW, 500 riječi) — ShuffleNetV2 + višegranski TCN
// (Ma, Wang, Petridis, Shen, Pantic: "Training Strategies for Improved Lip-Reading", ICASSP 2022).
// Priprema slike usta je ista kao u originalnom "legacy" postupku: poravnanje lica na prosječno lice
// (sličnost preko 5 stabilnih tačaka), isječak 96x96 oko usta, sivo, centar 88x88, normalizacija.

const MEAN_STABLE = [[128.87018, 137.30253], [92.52246, 94.36876], [112.77242, 94.94361], [145.52512, 94.535], [166.6771, 93.56562]];
const MP_STABLE = [2, 33, 133, 362, 263]; // dlib 33, 36, 39, 42, 45 -> MediaPipe
const MP_MOUTH = [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 375, 321, 405, 314, 17, 84, 181, 91, 146,
  78, 81, 13, 311, 308, 402, 14, 178];
const S = 88;

export class LRW {
  constructor() {
    this.session = null; this.labels = []; this.status = 'off'; this.ort = null;
    this.buf = []; // {t, g: Uint8Array}
    this.cv = document.createElement('canvas'); this.cv.width = S; this.cv.height = S;
    this.cx = this.cv.getContext('2d', { willReadFrequently: true });
    this.smooth = null; this.busy = false;
  }

  async load(base, onProgress) {
    if (this.status === 'ready' || this.status === 'loading') return;
    this.status = 'loading';
    try {
      const ort = await import(new URL('vendor/ort/ort.wasm.min.mjs', base).href);
      ort.env.wasm.wasmPaths = new URL('vendor/ort/', base).href;
      ort.env.wasm.numThreads = 1;
      this.ort = ort;
      this.labels = (await (await fetch(new URL('models/lrw_labels.txt', base))).text()).trim().split(/\s+/).map((w) => w.toLowerCase());
      const res = await fetch(new URL('models/lrw.onnx', base));
      if (!res.ok) throw new Error('model nije pronađen (models/lrw.onnx)');
      const bytes = await readWithProgress(res, onProgress);
      this.session = await ort.InferenceSession.create(bytes, { executionProviders: ['wasm'], graphOptimizationLevel: 'all' });
      this.status = 'ready';
    } catch (e) {
      console.warn('LRW', e);
      this.status = 'error'; this.error = e.message;
    }
  }

  // jedan frejm: isjeci i poravnaj usta. Radi uvijek (i bez modela): isti isječak služi i za
  // obilježja izgleda usta u ličnom rječniku.
  push(t, video, lm, W, H) {
    const src = MP_STABLE.map((i) => [lm[i].x * W, lm[i].y * H]);
    if (!this.smooth) this.smooth = src.map((p) => p.slice());
    else for (let k = 0; k < 5; k++) for (let j = 0; j < 2; j++) this.smooth[k][j] += (src[k][j] - this.smooth[k][j]) * 0.35;
    const T = similarity(this.smooth, MEAN_STABLE);
    let mx = 0, my = 0;
    for (const i of MP_MOUTH) { mx += lm[i].x * W; my += lm[i].y * H; }
    mx /= MP_MOUTH.length; my /= MP_MOUTH.length;
    const cx = Math.round(T.a * mx - T.b * my + T.tx), cy = Math.round(T.b * mx + T.a * my + T.ty);
    const x0 = cx - 44, y0 = cy - 44;
    const c = this.cx;
    c.setTransform(1, 0, 0, 1, 0, 0);
    c.fillStyle = '#000'; c.fillRect(0, 0, S, S);
    c.imageSmoothingEnabled = true; c.imageSmoothingQuality = 'high';
    c.setTransform(T.a, T.b, -T.b, T.a, T.tx - x0, T.ty - y0);
    c.drawImage(video, 0, 0, W, H);
    const d = c.getImageData(0, 0, S, S).data;
    const g = new Uint8Array(S * S);
    for (let i = 0, j = 0; i < g.length; i++, j += 4) g[i] = (0.299 * d[j] + 0.587 * d[j + 1] + 0.114 * d[j + 2] + 0.5) | 0;
    this.buf.push({ t, g });
    while (this.buf.length && t - this.buf[0].t > 7000) this.buf.shift();
    return g;
  }

  // klip od tačno 29 kadrova na 25 fps (1.16 s) centriran na trenutak c — isto kao u treningu (LRW)
  clip(c) {
    const out = [];
    let j = 0;
    for (let k = 0; k < 29; k++) {
      const t = c - 560 + k * 40;
      while (j < this.buf.length - 1 && Math.abs(this.buf[j + 1].t - t) <= Math.abs(this.buf[j].t - t)) j++;
      out.push(this.buf[j].g);
    }
    return out;
  }

  async run(frames) {
    const n = frames.length, data = new Float32Array(n * S * S);
    for (let k = 0; k < n; k++) { const g = frames[k]; for (let i = 0; i < S * S; i++) data[k * S * S + i] = (g[i] / 255 - 0.421) / 0.165; }
    const x = new this.ort.Tensor('float32', data, [1, 1, n, S, S]);
    const out = await this.session.run({ video: x });
    return softmax(out.logits.data);
  }

  // Prepoznaj iskaz [t0, t1]. Kratko = jedna riječ (prozor 1.16 s kao u treningu), duže = klizni prozori.
  async recognize(t0, t1) {
    if (this.status !== 'ready' || this.busy || this.buf.length < 10) return null;
    this.busy = true;
    try {
      const dur = t1 - t0, mid = (t0 + t1) / 2;
      if (dur <= 1500) {
        const p = await this.run(this.clip(mid));
        return { words: [top(p, this.labels, 1)[0]], top: top(p, this.labels, 5) };
      }
      const wins = [];
      for (let c = t0 + 450; c <= t1 - 350; c += 280) {
        const p = await this.run(this.clip(c));
        wins.push({ c, best: top(p, this.labels, 1)[0], top: top(p, this.labels, 5) });
      }
      // spoji susjedne prozore sa istom riječju, zadrži sigurne
      const words = [];
      for (const w of wins) {
        const last = words[words.length - 1];
        if (last && last.word === w.best.word && w.c - last.c < 700) { last.conf = Math.max(last.conf, w.best.conf); last.c = w.c; continue; }
        if (w.best.conf > 0.25) words.push({ ...w.best, c: w.c });
      }
      return { words: words.length ? words : [wins.sort((a, b) => b.best.conf - a.best.conf)[0].best], top: wins[0]?.top || [] };
    } finally { this.busy = false; }
  }
}

function similarity(src, dst) {
  let msx = 0, msy = 0, mdx = 0, mdy = 0;
  const n = src.length;
  for (let i = 0; i < n; i++) { msx += src[i][0]; msy += src[i][1]; mdx += dst[i][0]; mdy += dst[i][1]; }
  msx /= n; msy /= n; mdx /= n; mdy /= n;
  let ss = 0, sa = 0, sb = 0;
  for (let i = 0; i < n; i++) {
    const sx = src[i][0] - msx, sy = src[i][1] - msy, dx = dst[i][0] - mdx, dy = dst[i][1] - mdy;
    ss += sx * sx + sy * sy; sa += sx * dx + sy * dy; sb += sx * dy - sy * dx;
  }
  const a = sa / ss, b = sb / ss;
  return { a, b, tx: mdx - (a * msx - b * msy), ty: mdy - (b * msx + a * msy) };
}
function softmax(l) { let m = -Infinity; for (const v of l) m = Math.max(m, v); const e = Array.from(l, (v) => Math.exp(v - m)); const s = e.reduce((a, b) => a + b, 0); return e.map((v) => v / s); }
function top(p, labels, k) { return p.map((v, i) => ({ word: labels[i], conf: v })).sort((a, b) => b.conf - a.conf).slice(0, k); }

async function readWithProgress(res, onProgress) {
  const total = +res.headers.get('content-length') || 0;
  if (!res.body || !onProgress) return new Uint8Array(await res.arrayBuffer());
  const reader = res.body.getReader();
  const chunks = []; let got = 0;
  for (;;) { const { done, value } = await reader.read(); if (done) break; chunks.push(value); got += value.length; onProgress(got, total); }
  const out = new Uint8Array(got); let o = 0;
  for (const c of chunks) { out.set(c, o); o += c.length; }
  return out;
}
