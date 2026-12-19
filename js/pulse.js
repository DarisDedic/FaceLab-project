// Beskontaktno mjerenje pulsa (rPPG) iz boje kože čela i obraza — POS algoritam
// (Wang i sar., 2017) + FFT spektralna procjena.

export class Pulse {
  constructor() {
    this.samples = []; // {t, r, g, b}
    this.fs = 30;
    this.bpm = null;
    this.quality = 0;
    this.history = [];
    this.wave = [];
    this.lastCompute = 0;
  }
  reset() { this.samples = []; this.bpm = null; this.quality = 0; this.history = []; this.wave = []; }

  push(t, rgb, motion = 0) {
    if (!rgb) return;
    // pokret glave kvari signal: označi uzorak (kasnije smanjuje kvalitet)
    this.samples.push({ t, r: rgb[0], g: rgb[1], b: rgb[2], m: motion > 35 ? 1 : 0 });
    while (this.samples.length && t - this.samples[0].t > 16000) this.samples.shift();
    if (t - this.lastCompute > 500) { this.lastCompute = t; this.compute(); }
  }

  compute() {
    const s = this.samples;
    if (s.length < 60) return;
    const t1 = s[s.length - 1].t, t0 = Math.max(s[0].t, t1 - 10000);
    if (t1 - t0 < 6000) return;
    const fs = this.fs, n = Math.floor(((t1 - t0) / 1000) * fs);
    const R = new Float64Array(n), G = new Float64Array(n), B = new Float64Array(n);
    let j = 0;
    for (let k = 0; k < n; k++) {
      const t = t0 + (k * 1000) / fs;
      while (j < s.length - 2 && s[j + 1].t < t) j++;
      const a = s[j], b = s[j + 1] || a;
      const u = b.t > a.t ? Math.min(1, Math.max(0, (t - a.t) / (b.t - a.t))) : 0;
      R[k] = a.r + (b.r - a.r) * u; G[k] = a.g + (b.g - a.g) * u; B[k] = a.b + (b.b - a.b) * u;
    }
    const H = pos(R, G, B, Math.round(1.6 * fs));
    // spektar
    const N = 2048;
    const re = new Float64Array(N), im = new Float64Array(N);
    for (let k = 0; k < n; k++) re[k] = H[k] * (0.5 - 0.5 * Math.cos((2 * Math.PI * k) / (n - 1)));
    fft(re, im);
    const lo = Math.floor((0.7 * N) / fs), hi = Math.ceil((3.2 * N) / fs);
    let pk = lo, pv = 0, tot = 0;
    const P = new Float64Array(hi + 2);
    for (let k = lo; k <= hi + 1; k++) { P[k] = re[k] * re[k] + im[k] * im[k]; }
    for (let k = lo; k <= hi; k++) { tot += P[k]; if (P[k] > pv) { pv = P[k]; pk = k; } }
    // paraboličnja interpolacija vrha
    const a = P[pk - 1] || 0, b = P[pk], c = P[pk + 1] || 0;
    const off = (a - 2 * b + c) !== 0 ? (0.5 * (a - c)) / (a - 2 * b + c) : 0;
    const f = ((pk + off) * fs) / N;
    const bw = Math.ceil((0.12 * N) / fs);
    let sig = 0;
    for (let k = pk - bw; k <= pk + bw; k++) sig += P[k] || 0;
    const snr = sig / Math.max(1e-9, tot - sig);
    const bpm = f * 60;
    this.history.push(bpm);
    if (this.history.length > 7) this.history.shift();
    const sorted = [...this.history].sort((x, y) => x - y);
    const med = sorted[Math.floor(sorted.length / 2)];
    // stabilnost: koliko se zadnje procjene slažu (šum skače, pravi puls je stabilan)
    const mad = sorted.reduce((a, v) => a + Math.abs(v - med), 0) / sorted.length;
    const stab = this.history.length >= 3 ? Math.exp(-mad / 6) : 0.5;
    let moved = 0, cnt = 0;
    for (const x of s) if (x.t >= t0) { moved += x.m; cnt++; }
    const motionOk = cnt ? 1 - Math.min(1, (moved / cnt) * 2) : 1;
    this.quality = Math.max(0, Math.min(1, ((snr - 0.3) / 1.2) * stab * 1.4 * motionOk));
    if (this.quality > 0.15) this.bpm = med;
    // valni oblik za prikaz (zadnjih ~5 s, filtrirano)
    const tail = H.slice(Math.max(0, n - 5 * fs));
    this.wave = smooth(Array.from(tail), 2);
  }
}

function pos(R, G, B, l) {
  const n = R.length, H = new Float64Array(n);
  for (let s = 0; s + l <= n; s++) {
    let mr = 0, mg = 0, mb = 0;
    for (let k = s; k < s + l; k++) { mr += R[k]; mg += G[k]; mb += B[k]; }
    mr /= l; mg /= l; mb /= l;
    if (!mr || !mg || !mb) continue;
    const S1 = new Float64Array(l), S2 = new Float64Array(l);
    let m1 = 0, m2 = 0;
    for (let k = 0; k < l; k++) {
      const r = R[s + k] / mr, g = G[s + k] / mg, b = B[s + k] / mb;
      S1[k] = g - b; S2[k] = -2 * r + g + b; m1 += S1[k]; m2 += S2[k];
    }
    m1 /= l; m2 /= l;
    let v1 = 0, v2 = 0;
    for (let k = 0; k < l; k++) { v1 += (S1[k] - m1) ** 2; v2 += (S2[k] - m2) ** 2; }
    const alpha = Math.sqrt(v1 / Math.max(1e-12, v2));
    let mh = 0;
    const h = new Float64Array(l);
    for (let k = 0; k < l; k++) { h[k] = S1[k] + alpha * S2[k]; mh += h[k]; }
    mh /= l;
    for (let k = 0; k < l; k++) H[s + k] += h[k] - mh;
  }
  return H;
}

function smooth(a, r) {
  return a.map((_, i) => { let s = 0, c = 0; for (let k = -r; k <= r; k++) { const v = a[i + k]; if (v !== undefined) { s += v; c++; } } return s / c; });
}

// In-place radix-2 FFT
export function fft(re, im) {
  const n = re.length;
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) { [re[i], re[j]] = [re[j], re[i]]; [im[i], im[j]] = [im[j], im[i]]; }
  }
  for (let len = 2; len <= n; len <<= 1) {
    const ang = (-2 * Math.PI) / len, wr = Math.cos(ang), wi = Math.sin(ang);
    for (let i = 0; i < n; i += len) {
      let cr = 1, ci = 0;
      for (let k = 0; k < len / 2; k++) {
        const ar = re[i + k], ai = im[i + k];
        const br = re[i + k + len / 2] * cr - im[i + k + len / 2] * ci;
        const bi = re[i + k + len / 2] * ci + im[i + k + len / 2] * cr;
        re[i + k] = ar + br; im[i + k] = ai + bi;
        re[i + k + len / 2] = ar - br; im[i + k + len / 2] = ai - bi;
        const t = cr * wr - ci * wi; ci = cr * wi + ci * wr; cr = t;
      }
    }
  }
}

// Prosječna boja kože u ROI pravougaonicima (čelo + oba obraza)
export function sampleSkin(ctx, lm, W, H) {
  const P = (i) => ({ x: lm[i].x * W, y: lm[i].y * H });
  const fw = Math.abs(P(454).x - P(234).x);
  const top = P(10), glab = P(9), bl = P(105), br = P(334);
  const fy0 = top.y + (glab.y - top.y) * 0.2, fy1 = top.y + (glab.y - top.y) * 0.75;
  const rois = [
    [Math.min(bl.x, br.x), fy0, Math.abs(br.x - bl.x), fy1 - fy0],
  ];
  const s = fw * 0.11;
  for (const i of [205, 425]) { const c = P(i); rois.push([c.x - s / 2, c.y - s / 2, s, s]); }
  let r = 0, g = 0, b = 0, n = 0;
  for (const [x, y, w, h] of rois) {
    const X = Math.max(0, Math.round(x)), Y = Math.max(0, Math.round(y));
    const ww = Math.min(W - X, Math.round(w)), hh = Math.min(H - Y, Math.round(h));
    if (ww < 3 || hh < 3) continue;
    const d = ctx.getImageData(X, Y, ww, hh).data;
    for (let k = 0; k < d.length; k += 4) {
      const R = d[k], G = d[k + 1], B = d[k + 2];
      const sum = R + G + B;
      if (sum < 60 || sum > 720 || R < G) continue; // grubi filter kože
      r += R; g += G; b += B; n++;
    }
  }
  return { rgb: n > 30 ? [r / n, g / n, b / n] : null, rois };
}
