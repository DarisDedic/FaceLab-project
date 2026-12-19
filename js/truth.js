// Analiza iskaza ("detektor laži"): mjeri fiziološke i bihevioralne znakove stresa
// i kognitivnog opterećenja u odnosu na lični bazni nivo (kalibraciju).
// VAŽNO: nijedan od ovih znakova ne dokazuje laž — mjeri odstupanje od baze.

import { avg2, diff2, gazeFromBs, clamp } from './face.js';

export const METRICS = [
  { key: 'hr', label: 'Puls', unit: 'bpm', w: 1.2, sdMin: 3, prior: [75, 10], two: false, fmt: (v) => v.toFixed(0) },
  { key: 'blink', label: 'Treptanje', unit: '/min', w: 0.9, sdMin: 5, prior: [17, 8], two: true, fmt: (v) => v.toFixed(0) },
  { key: 'gaze', label: 'Skretanje pogleda', unit: '%', w: 1.0, sdMin: 0.08, prior: [0.12, 0.12], two: false, fmt: (v) => (v * 100).toFixed(0) },
  { key: 'head', label: 'Pokreti glave', unit: '°/s', w: 0.6, sdMin: 3, prior: [7, 5], two: true, fmt: (v) => v.toFixed(1) },
  { key: 'lip', label: 'Stiskanje usana', unit: '', w: 1.0, sdMin: 0.04, prior: [0.08, 0.06], two: false, fmt: (v) => (v * 100).toFixed(0) },
  { key: 'tension', label: 'Napetost lica', unit: '', w: 0.8, sdMin: 0.04, prior: [0.12, 0.08], two: false, fmt: (v) => (v * 100).toFixed(0) },
  { key: 'asym', label: 'Asimetrija izraza', unit: '', w: 0.6, sdMin: 0.02, prior: [0.05, 0.03], two: false, fmt: (v) => (v * 100).toFixed(1) },
  { key: 'micro', label: 'Mikroizrazi', unit: '/min', w: 1.2, sdMin: 2.5, prior: [2, 3], two: false, fmt: (v) => v.toFixed(1) },
  { key: 'latency', label: 'Latencija odgovora', unit: 's', w: 1.0, sdMin: 0.35, prior: [1.0, 0.6], two: true, fmt: (v) => v.toFixed(2), perQuestion: true },
];
export const MKEY = Object.fromEntries(METRICS.map((m) => [m.key, m]));

// Kanali emocija (FACS-aproksimacija iz blendshape signala). Kad osoba govori,
// koriste se samo komponente gornjeg dijela lica da govor ne bi davao lažne mikroizraze.
export const EMOTIONS = [
  { key: 'joy', label: 'Sreća', up: () => 0, low: (b) => avg2(b, 'mouthSmile') * 0.8 + avg2(b, 'cheekSquint') * 0.4 },
  { key: 'surprise', label: 'Iznenađenje', up: (b) => (b.browInnerUp + avg2(b, 'browOuterUp') + avg2(b, 'eyeWide')) / 3, low: (b) => b.jawOpen * 0.5 },
  { key: 'fear', label: 'Strah', up: (b) => (b.browInnerUp + avg2(b, 'eyeWide')) / 2, low: (b) => avg2(b, 'mouthStretch') * 0.6 },
  { key: 'anger', label: 'Ljutnja', up: (b) => avg2(b, 'browDown') * 0.8 + avg2(b, 'eyeSquint') * 0.3, low: (b) => avg2(b, 'mouthPress') * 0.4 },
  { key: 'disgust', label: 'Gađenje', up: (b) => avg2(b, 'noseSneer'), low: (b) => avg2(b, 'mouthUpperUp') * 0.5 },
  { key: 'sadness', label: 'Tuga', up: (b) => b.browInnerUp * 0.5, low: (b) => avg2(b, 'mouthFrown') * 0.7 },
  { key: 'contempt', label: 'Prezir', up: () => 0, low: (b) => diff2(b, 'mouthSmile') * 1.2 + diff2(b, 'mouthDimple') * 0.8 },
];

class MicroDetector {
  constructor(key) { this.key = key; this.base = 0; this.state = 0; this.on = 0; this.peak = 0; this.init = false; }
  update(t, v, dt, thr) {
    if (!this.init) { this.base = v; this.init = true; return null; }
    const e = v - this.base;
    let ev = null;
    if (this.state === 0) {
      this.base += (v - this.base) * Math.min(1, dt * 0.6);
      if (e > thr) { this.state = 1; this.on = t; this.peak = e; }
    } else {
      this.peak = Math.max(this.peak, e);
      if (e < thr * 0.5) {
        const dur = t - this.on;
        this.state = 0;
        if (dur >= 40 && dur <= 500 && this.peak > thr * 1.2) ev = { t: this.on, ch: this.key, dur, peak: this.peak, kind: 'micro' };
        else if (dur > 500) ev = { t: this.on, ch: this.key, dur, peak: this.peak, kind: 'macro' };
      } else if (t - this.on > 4000) { this.state = 0; this.base = v; }
    }
    return ev;
  }
}

export class TruthAnalyzer {
  constructor() {
    this.frames = []; // {t, off, head, lip, tension, asym, hr, speaking}
    this.blinks = [];
    this.events = []; // mikro/makro izrazi
    this.blinkOn = false;
    this.prevPose = null;
    this.headSpeed = 0;
    this.gazeCenter = null;
    this.offThr = 14; // stepeni
    this.microThr = 0.16;
    this.det = EMOTIONS.map((e) => new MicroDetector(e.key));
    this.emo = {};
    this.emoBase = {};
    this.baseline = null;
    this.calib = null;
    this.questions = [];
    this.cur = null;
    this.series = []; // {t, score}
    this.live = { score: 0, metrics: {}, z: {} };
    this.speaking = false;
    this.lastSpeechEnd = 0;
    this.lastTick = 0;
    this.lastT = 0;
    this.smile = { genuine: false, level: 0 };
    this.onQuestionDone = null;
    this.onCalibDone = null;
  }

  resetSession() {
    this.frames = []; this.blinks = []; this.events = []; this.series = []; this.questions = []; this.cur = null;
  }

  // jedan frejm analize
  frame(t, bs, pose, speaking, hr) {
    const dt = this.lastT ? Math.max(0.001, (t - this.lastT) / 1000) : 1 / 30;
    this.lastT = t;
    const blink = avg2(bs, 'eyeBlink');
    if (!this.blinkOn && blink > 0.5) { this.blinkOn = true; this.blinks.push(t); }
    else if (this.blinkOn && blink < 0.32) this.blinkOn = false;

    // brzina pokreta glave
    if (pose && this.prevPose) {
      const s = (Math.abs(pose.yaw - this.prevPose.yaw) + Math.abs(pose.pitch - this.prevPose.pitch) + Math.abs(pose.roll - this.prevPose.roll)) / dt;
      this.headSpeed += (Math.min(s, 200) - this.headSpeed) * Math.min(1, dt * 6);
    }
    this.prevPose = pose;

    // pogled = poza glave + položaj očiju
    let off = null;
    if (pose && blink < 0.4) {
      const g = gazeFromBs(bs);
      const gy = pose.yaw + g.h * 35, gp = pose.pitch + g.v * 25;
      if (!this.gazeCenter) this.gazeCenter = { y: gy, p: gp };
      if (!this.baseline) { this.gazeCenter.y += (gy - this.gazeCenter.y) * 0.01; this.gazeCenter.p += (gp - this.gazeCenter.p) * 0.01; }
      if (this.calib) this.calib.gaze.push([gy, gp]);
      off = Math.hypot(gy - this.gazeCenter.y, gp - this.gazeCenter.p) > this.offThr ? 1 : 0;
      this.gaze = { y: gy - this.gazeCenter.y, p: gp - this.gazeCenter.p };
    }

    const lip = speaking ? null : avg2(bs, 'mouthPress') + 0.5 * ((bs.mouthRollLower || 0) + (bs.mouthRollUpper || 0)) / 2;
    const tension = avg2(bs, 'browDown') + avg2(bs, 'eyeSquint') * 0.5 + avg2(bs, 'noseSneer') * 0.5;
    const pairs = speaking ? ['browDown', 'eyeSquint', 'noseSneer', 'browOuterUp', 'cheekSquint'] : ['browDown', 'eyeSquint', 'noseSneer', 'browOuterUp', 'cheekSquint', 'mouthSmile', 'mouthDimple', 'mouthPress'];
    let asym = 0;
    for (const p of pairs) asym += diff2(bs, p);
    asym /= pairs.length;

    // emocije i mikroizrazi
    for (let i = 0; i < EMOTIONS.length; i++) {
      const e = EMOTIONS[i];
      const v = (e.up(bs) || 0) + (speaking ? 0 : e.low(bs) || 0);
      this.emo[e.key] = v;
      if (this.emoBase[e.key] === undefined) this.emoBase[e.key] = v;
      this.emoBase[e.key] += (v - this.emoBase[e.key]) * Math.min(1, dt * 0.15);
      if (blink < 0.4) {
        const ev = this.det[i].update(t, v, dt, this.microThr);
        if (ev) { this.events.push(ev); this.onEvent?.(ev); }
      }
    }
    const sm = avg2(bs, 'mouthSmile');
    this.smile = { level: sm, genuine: sm > 0.3 && avg2(bs, 'cheekSquint') > 0.18 };

    // govor -> latencija odgovora
    if (speaking && !this.speaking) this._speechStart(t);
    if (!speaking && this.speaking) this.lastSpeechEnd = t;
    this.speaking = speaking;

    this.frames.push({ t, off, head: this.headSpeed, lip, tension, asym, hr, speaking });

    if (t - this.lastTick > 250) { this.lastTick = t; this._tick(t); }
  }

  _speechStart(t) {
    const q = this.cur;
    if (q && q.tSpeech == null && t > q.tAsk) { q.tSpeech = t; q.latency = (t - q.tAsk) / 1000; }
  }

  _idx(t) { // binarna pretraga prvog frejma >= t
    let lo = 0, hi = this.frames.length;
    while (lo < hi) { const m = (lo + hi) >> 1; if (this.frames[m].t < t) lo = m + 1; else hi = m; }
    return lo;
  }
  _count(arr, t0, t1) { let c = 0; for (let i = arr.length - 1; i >= 0; i--) { const t = arr[i].t ?? arr[i]; if (t < t0) break; if (t <= t1) c++; } return c; }

  aggregate(t0, t1, rateT0 = t0) {
    const i0 = this._idx(t0);
    const acc = { hr: [0, 0], gaze: [0, 0], head: [0, 0], lip: [0, 0], tension: [0, 0], asym: [0, 0] };
    for (let i = i0; i < this.frames.length; i++) {
      const f = this.frames[i];
      if (f.t > t1) break;
      if (f.hr) { acc.hr[0] += f.hr; acc.hr[1]++; }
      if (f.off != null) { acc.gaze[0] += f.off; acc.gaze[1]++; }
      acc.head[0] += f.head; acc.head[1]++;
      if (f.lip != null) { acc.lip[0] += f.lip; acc.lip[1]++; }
      acc.tension[0] += f.tension; acc.tension[1]++;
      acc.asym[0] += f.asym; acc.asym[1]++;
    }
    const m = {};
    for (const k in acc) if (acc[k][1] > 3) m[k] = acc[k][0] / acc[k][1];
    const mins = Math.max(1 / 60, (t1 - rateT0) / 60000);
    m.blink = this._count(this.blinks, rateT0, t1) / mins;
    m.micro = this.events.filter((e) => e.kind === 'micro' && e.t >= rateT0 && e.t <= t1).length / mins;
    return m;
  }

  // standardizovana odstupanja i ukupni indeks 0-100
  score(m) {
    const z = {};
    let s = 0, w = 0;
    for (const d of METRICS) {
      const v = m[d.key];
      if (v == null || Number.isNaN(v)) continue;
      const b = this.baseline?.[d.key] || { mean: d.prior[0], sd: d.prior[1] };
      const zz = (v - b.mean) / Math.max(b.sd, d.sdMin);
      z[d.key] = zz;
      const c = clamp((d.two ? Math.abs(zz) * 0.85 : zz) - 0.3, 0, 4);
      s += c * d.w; w += d.w;
    }
    const sc = w ? 100 * (1 - Math.exp(-s / w / 1.1)) : 0;
    return { score: sc, z };
  }

  _tick(t) {
    const m = this.aggregate(t - 6000, t, t - 20000);
    if (this.cur?.latency != null) m.latency = this.cur.latency;
    const { score, z } = this.score(m);
    this.live = { score, metrics: m, z };
    this.series.push({ t, score, q: this.cur?.id ?? null });
    if (this.series.length > 4000) this.series.shift();

    if (this.calib) {
      const c = this.calib;
      c.snaps.push(this.aggregate(t - 6000, t, c.t0));
      if (c.prompts && t - c.lastPrompt > c.every) {
        c.lastPrompt = t;
        const p = c.prompts[c.pi++ % c.prompts.length];
        this.ask(p, t, true);
        this.onPrompt?.(p);
      }
      c.progress = (t - c.t0) / c.dur;
      if (t - c.t0 >= c.dur) this._finishCalib(t);
    }
    const q = this.cur;
    if (q) {
      if (q.tSpeech != null && !this.speaking && this.lastSpeechEnd > q.tSpeech && t - this.lastSpeechEnd > (q.calib ? 1200 : 2500)) this.finish(this.lastSpeechEnd + 600);
      else if (q.tSpeech == null && t - q.tAsk > 15000) this.finish(t);
    }
  }

  ask(text, t = performance.now(), calib = false) {
    if (this.cur) this.finish(t);
    const num = calib ? null : this.questions.filter((x) => !x.calib).length + 1;
    const q = { id: this.questions.length + 1, num, text: text || `Pitanje ${num}`, tAsk: t, tSpeech: null, latency: null, tEnd: null, calib };
    this.questions.push(q);
    this.cur = q;
    return q;
  }

  finish(t = performance.now()) {
    const q = this.cur;
    if (!q) return null;
    this.cur = null;
    q.tEnd = Math.max(t, q.tAsk + 1500);
    const m = this.aggregate(q.tAsk, q.tEnd);
    if (q.latency != null) m.latency = q.latency;
    q.metrics = m;
    const r = this.score(m);
    q.score = r.score; q.z = r.z;
    q.events = this.events.filter((e) => e.t >= q.tAsk && e.t <= q.tEnd);
    q.verdict = verdict(q.score, !!this.baseline);
    if (!q.calib) this.onQuestionDone?.(q);
    return q;
  }

  startCalibration(prompts, durMs = 45000) {
    this.baseline = null;
    this.gazeCenter = null;
    this.calib = { t0: performance.now(), dur: durMs, snaps: [], gaze: [], prompts, pi: 0, lastPrompt: -1e9, every: 7000, progress: 0 };
  }
  cancelCalibration() { this.calib = null; if (this.cur?.calib) this.cur = null; }

  _finishCalib(t) {
    const c = this.calib;
    this.calib = null;
    if (this.cur?.calib) this.finish(t);
    const snaps = c.snaps.slice(Math.floor(c.snaps.length * 0.15));
    const base = {};
    for (const d of METRICS) {
      if (d.key === 'latency') continue;
      const v = snaps.map((s) => s[d.key]).filter((x) => x != null && !Number.isNaN(x));
      if (v.length < 4) continue;
      const mean = v.reduce((a, b) => a + b, 0) / v.length;
      const sd = Math.sqrt(v.reduce((a, b) => a + (b - mean) ** 2, 0) / v.length);
      base[d.key] = { mean, sd: Math.max(sd, d.sdMin) };
    }
    const full = this.aggregate(c.t0, t);
    // stope događaja: Poissonova procjena varijabilnosti u prozoru od 20 s
    for (const k of ['blink', 'micro']) base[k] = { mean: full[k], sd: Math.max(MKEY[k].sdMin, Math.sqrt(Math.max(full[k], 1) * 3)) };
    const lats = this.questions.filter((q) => q.calib && q.latency != null && q.tAsk >= c.t0).map((q) => q.latency);
    if (lats.length) {
      const mean = lats.reduce((a, b) => a + b, 0) / lats.length;
      const sd = Math.sqrt(lats.reduce((a, b) => a + (b - mean) ** 2, 0) / lats.length);
      base.latency = { mean, sd: Math.max(sd, MKEY.latency.sdMin), n: lats.length };
    }
    if (c.gaze.length > 20) {
      const ys = c.gaze.map((g) => g[0]).sort((a, b) => a - b), ps = c.gaze.map((g) => g[1]).sort((a, b) => a - b);
      this.gazeCenter = { y: ys[ys.length >> 1], p: ps[ps.length >> 1] };
    }
    base.t = Date.now();
    this.baseline = base;
    this.onCalibDone?.(base);
  }
}

export function verdict(score, calibrated) {
  if (score < 35) return { level: 0, text: 'U okviru baze' };
  if (score < 60) return { level: 1, text: 'Povišen stres' };
  return { level: 2, text: calibrated ? 'Visok stres — provjeriti' : 'Visok stres (bez kalibracije)' };
}

export const CALIB_PROMPTS = [
  'Kako se zoveš?',
  'Koji je danas dan u sedmici?',
  'Koje je boje nebo po vedrom danu?',
  'U kojem gradu živiš?',
  'Koliko je dva plus tri?',
  'Šta si danas jeo ili pila?',
  'Kako se zove tvoja ulica?',
];
