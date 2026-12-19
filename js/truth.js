// Analiza iskaza ("detektor laži") v2
// Metodologija po uzoru na poligrafski test kontrolnih pitanja (CQT) i ESS bodovanje:
//  1. Kalibracija: robusni lični bazni nivo (medijana / MAD), neutralno lice, prag treptanja, glas.
//  2. Svako pitanje = podražaj. Mjeri se FAZNA reakcija: promjena u odnosu na 4 s prije pitanja
//     (puls), te odstupanje od baze tokom odgovora (glas, pogled, lice, treptanje, latencija).
//  3. Relevantna pitanja (R) se porede sa kontrolnim (K): jača reakcija na R nego na K = znak obmane,
//     jača na K = znak istinitosti. Zbir po kanalima daje ocjenu kao kod ESS bodovanja.
// VAŽNO: nijedan od ovih znakova ne dokazuje laž.

import { avg2, diff2, gazeFromBs, clamp } from './face.js?v=4';

// Kanali po pitanju. two = odstupanje u oba smjera je znak (npr. treptanje: potiskivanje ili nalet).
export const CHANNELS = [
  { key: 'hr', label: 'Puls (reakcija)', unit: 'bpm', w: 1.4, ess: 2, two: false, sdMin: 2.5, prior: [0, 3], fmt: (v) => (v >= 0 ? '+' : '') + v.toFixed(1) },
  { key: 'f0', label: 'Visina glasa', unit: 'Hz', w: 1.2, ess: 2, two: false, sdMin: 6, prior: [0, 12], fmt: (v) => (v >= 0 ? '+' : '') + v.toFixed(0), rel: true },
  { key: 'latency', label: 'Latencija', unit: 's', w: 1.0, ess: 1, two: false, sdMin: 0.3, prior: [1.0, 0.5], fmt: (v) => v.toFixed(2) },
  { key: 'act', label: 'Aktivnost lica', unit: '', w: 1.0, ess: 1, two: false, sdMin: 0.08, prior: [0.15, 0.12], fmt: (v) => (v * 100).toFixed(0) },
  { key: 'micro', label: 'Mikroizrazi', unit: '', w: 1.0, ess: 1, two: false, sdMin: 0.6, prior: [0.3, 0.6], fmt: (v) => v.toFixed(1) },
  { key: 'blink', label: 'Treptanje', unit: '/min', w: 0.8, ess: 1, two: true, sdMin: 5, prior: [17, 8], fmt: (v) => v.toFixed(0) },
  { key: 'gaze', label: 'Skretanje pogleda', unit: '%', w: 0.8, ess: 1, two: false, sdMin: 0.08, prior: [0.12, 0.12], fmt: (v) => (v * 100).toFixed(0) },
  { key: 'lip', label: 'Stiskanje usana', unit: '', w: 0.8, ess: 1, two: false, sdMin: 0.04, prior: [0.08, 0.06], fmt: (v) => (v * 100).toFixed(0) },
  { key: 'hes', label: 'Oklijevanje u govoru', unit: '/10s', w: 0.8, ess: 1, two: false, sdMin: 0.8, prior: [1, 1], fmt: (v) => v.toFixed(1) },
  { key: 'head', label: 'Pokreti glave', unit: '°/s', w: 0.5, ess: 0, two: true, sdMin: 3, prior: [7, 5], fmt: (v) => v.toFixed(1) },
  { key: 'asym', label: 'Asimetrija lica', unit: '', w: 0.5, ess: 0, two: false, sdMin: 0.02, prior: [0.05, 0.03], fmt: (v) => (v * 100).toFixed(1) },
  { key: 'db', label: 'Jačina glasa', unit: 'dB', w: 0.4, ess: 0, two: true, sdMin: 2.5, prior: [0, 5], fmt: (v) => (v >= 0 ? '+' : '') + v.toFixed(1), rel: true },
];
export const CH = Object.fromEntries(CHANNELS.map((c) => [c.key, c]));
const AUTO_MIN = 80;        // ~20 s posmatranja (4 uzorka/s) prije prve automatske baze
const AUTO_SPAN = 180000;   // automatska baza prati zadnje 3 minute

// Kanali za prikaz uživo (klizni prozor)
export const LIVE = ['hr', 'blink', 'gaze', 'act', 'lip', 'micro', 'head', 'f0'];

const UPPER = ['browDownLeft', 'browDownRight', 'browInnerUp', 'browOuterUpLeft', 'browOuterUpRight', 'eyeSquintLeft', 'eyeSquintRight', 'eyeWideLeft', 'eyeWideRight', 'noseSneerLeft', 'noseSneerRight', 'cheekSquintLeft', 'cheekSquintRight'];
const LOWER = ['mouthPressLeft', 'mouthPressRight', 'mouthFrownLeft', 'mouthFrownRight', 'mouthDimpleLeft', 'mouthDimpleRight', 'mouthStretchLeft', 'mouthStretchRight', 'mouthRollLower', 'mouthRollUpper', 'mouthShrugLower'];

export const EMOTIONS = [
  { key: 'joy', label: 'Sreća', leak: 0.5, up: () => 0, low: (b) => avg2(b, 'mouthSmile') * 0.8 + avg2(b, 'cheekSquint') * 0.4 },
  { key: 'surprise', label: 'Iznenađenje', leak: 1, up: (b) => (b.browInnerUp + avg2(b, 'browOuterUp') + avg2(b, 'eyeWide')) / 3, low: (b) => b.jawOpen * 0.5 },
  { key: 'fear', label: 'Strah', leak: 1.5, up: (b) => (b.browInnerUp + avg2(b, 'eyeWide')) / 2, low: (b) => avg2(b, 'mouthStretch') * 0.6 },
  { key: 'anger', label: 'Ljutnja', leak: 1.3, up: (b) => avg2(b, 'browDown') * 0.8 + avg2(b, 'eyeSquint') * 0.3, low: (b) => avg2(b, 'mouthPress') * 0.4 },
  { key: 'disgust', label: 'Gađenje', leak: 1.5, up: (b) => avg2(b, 'noseSneer'), low: (b) => avg2(b, 'mouthUpperUp') * 0.5 },
  { key: 'sadness', label: 'Tuga', leak: 1, up: (b) => b.browInnerUp * 0.5, low: (b) => avg2(b, 'mouthFrown') * 0.7 },
  { key: 'contempt', label: 'Prezir', leak: 1.5, up: () => 0, low: (b) => diff2(b, 'mouthSmile') * 1.2 + diff2(b, 'mouthDimple') * 0.8 },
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

// robusna statistika
export function robust(v, sdMin = 0) {
  const a = v.filter((x) => x != null && Number.isFinite(x)).sort((x, y) => x - y);
  if (!a.length) return null;
  const med = a[a.length >> 1];
  const dev = a.map((x) => Math.abs(x - med)).sort((x, y) => x - y);
  const mad = dev[dev.length >> 1] * 1.4826;
  return { mean: med, sd: Math.max(mad, sdMin), n: a.length };
}
const mean = (a) => { let s = 0, n = 0; for (const x of a) if (x != null && Number.isFinite(x)) { s += x; n++; } return n ? s / n : null; };

export class TruthAnalyzer {
  constructor() {
    this.frames = [];   // video ~30 Hz
    this.audio = [];    // ~40 Hz {t, sp, f0, db}
    this.hrs = [];      // ~2 Hz {t, bpm, q}
    this.blinks = [];
    this.events = [];
    this.det = EMOTIONS.map((e) => new MicroDetector(e.key));
    this.emo = {}; this.emoBase = {};
    this.neutral = null; // {name: {mean, sd}} iz kalibracije
    this.run = {};        // tekuća procjena neutralnog lica prije kalibracije
    this.earOpen = 0.28; this.blinkOn = false; this.ear = 0.3;
    this.prevPose = null; this.headSpeed = 0;
    this.gazeCenter = null; this.offThr = 14; this.microThr = 0.16;
    this.baseline = null; this.calib = null;
    this.questions = []; this.cur = null; this.series = [];
    this.live = { score: 0, metrics: {}, z: {} };
    this.speaking = false; this.audioSpeaking = false; this.useAudio = false;
    this.lastSpeechEnd = 0; this.lastTick = 0; this.lastT = 0; this.lastHrT = 0;
    this.smile = { genuine: false, level: 0 };
    // automatska lična baza (bez ručne kalibracije): robusni prosjek zadnje ~3 min
    this.autoBase = null; this.autoSnaps = []; this.lastAuto = 0; this.autoSince = null;
  }

  // baza koja se koristi: ručna kalibracija ako postoji, inače automatska
  get base() { return this.baseline || this.autoBase; }
  get baseKind() { return this.baseline ? 'calib' : this.autoBase ? 'auto' : null; }
  get autoProgress() { return Math.min(1, this.autoSnaps.length / AUTO_MIN); }

  resetSession() { this.frames = []; this.audio = []; this.hrs = []; this.blinks = []; this.events = []; this.series = []; this.questions = []; this.cur = null; }

  // ------------------------------------------------------------------ ulazi
  hr(t, bpm, q) { if (bpm && t - this.lastHrT > 450) { this.lastHrT = t; this.hrs.push({ t, bpm, q }); } }

  audioFrame(t, a) {
    this.useAudio = true;
    this.audio.push({ t, sp: a.speaking ? 1 : 0, f0: a.f0 || 0, db: a.db });
    if (this.audio.length > 40 * 60 * 30) this.audio.splice(0, 40 * 60);
    if (a.speaking && !this.audioSpeaking) this._speechStart(t, 'audio');
    if (!a.speaking && this.audioSpeaking) this.lastSpeechEnd = Math.max(this.lastSpeechEnd, t);
    this.audioSpeaking = a.speaking;
  }

  frame(t, bs, pose, speaking, lm) {
    const dt = this.lastT ? Math.max(0.001, (t - this.lastT) / 1000) : 1 / 30;
    this.lastT = t;

    // treptanje: omjer otvorenosti oka (EAR) iz tačaka, prag prilagođen osobi + blendshape potvrda
    if (lm) {
      const ear = (earOf(lm, [33, 160, 158, 133, 153, 144]) + earOf(lm, [263, 387, 385, 362, 380, 373])) / 2;
      this.ear = ear;
      if (ear > this.earOpen * 0.85) this.earOpen += (ear - this.earOpen) * Math.min(1, dt * 0.5);
      else if (ear > this.earOpen) this.earOpen = ear;
    }
    const bsBlink = avg2(bs, 'eyeBlink');
    const closed = this.ear < this.earOpen * 0.62 || bsBlink > 0.6;
    const open = this.ear > this.earOpen * 0.78 && bsBlink < 0.4;
    if (!this.blinkOn && closed) { this.blinkOn = true; this.blinks.push(t); }
    else if (this.blinkOn && open) this.blinkOn = false;
    const eyesClosed = this.blinkOn;

    if (pose && this.prevPose) {
      const s = (Math.abs(pose.yaw - this.prevPose.yaw) + Math.abs(pose.pitch - this.prevPose.pitch) + Math.abs(pose.roll - this.prevPose.roll)) / dt;
      this.headSpeed += (Math.min(s, 200) - this.headSpeed) * Math.min(1, dt * 6);
    }
    this.prevPose = pose;

    let off = null;
    if (pose && !eyesClosed) {
      const g = gazeFromBs(bs);
      const gy = pose.yaw + g.h * 35, gp = pose.pitch + g.v * 25;
      if (!this.gazeCenter) this.gazeCenter = { y: gy, p: gp };
      if (!this.baseline) { this.gazeCenter.y += (gy - this.gazeCenter.y) * 0.01; this.gazeCenter.p += (gp - this.gazeCenter.p) * 0.01; }
      if (this.calib) this.calib.gaze.push([gy, gp]);
      off = Math.hypot(gy - this.gazeCenter.y, gp - this.gazeCenter.p) > this.offThr ? 1 : 0;
      this.gaze = { y: gy - this.gazeCenter.y, p: gp - this.gazeCenter.p };
    }

    // aktivnost lica u odnosu na neutralno lice (FACS-slično, normalizovano po osobi)
    const names = speaking ? UPPER : UPPER.concat(LOWER);
    let act = 0;
    for (const n of names) {
      const v = bs[n] || 0;
      const r = this.run[n] || (this.run[n] = { m: v, v: 0.01 });
      if (!this.calib && !this.neutral) { r.m += (v - r.m) * Math.min(1, dt * 0.05); r.v += ((v - r.m) ** 2 - r.v) * Math.min(1, dt * 0.05); }
      if (this.calib && !speaking) (this.calib.bs[n] ||= []).push(v);
      const nb = this.neutral?.[n] || { mean: r.m, sd: Math.sqrt(r.v) };
      act += Math.max(0, (v - nb.mean) / Math.max(0.03, nb.sd) - 1.5);
    }
    act = Math.min(3, act / names.length);

    const lip = speaking ? null : avg2(bs, 'mouthPress') + 0.5 * ((bs.mouthRollLower || 0) + (bs.mouthRollUpper || 0)) / 2;
    const pairs = speaking ? ['browDown', 'eyeSquint', 'noseSneer', 'browOuterUp', 'cheekSquint'] : ['browDown', 'eyeSquint', 'noseSneer', 'browOuterUp', 'cheekSquint', 'mouthSmile', 'mouthDimple', 'mouthPress'];
    let asym = 0;
    for (const p of pairs) asym += diff2(bs, p);
    asym /= pairs.length;

    for (let i = 0; i < EMOTIONS.length; i++) {
      const e = EMOTIONS[i];
      const v = (e.up(bs) || 0) + (speaking ? 0 : e.low(bs) || 0);
      this.emo[e.key] = v;
      if (this.emoBase[e.key] === undefined) this.emoBase[e.key] = v;
      this.emoBase[e.key] += (v - this.emoBase[e.key]) * Math.min(1, dt * 0.15);
      if (!eyesClosed && this.headSpeed < 60) {
        const ev = this.det[i].update(t, v, dt, this.microThr);
        if (ev) { ev.leak = e.leak; this.events.push(ev); this.onEvent?.(ev); }
      }
    }
    const sm = avg2(bs, 'mouthSmile');
    this.smile = { level: sm, genuine: sm > 0.3 && avg2(bs, 'cheekSquint') > 0.18 };

    if (!this.useAudio) {
      if (speaking && !this.speaking) this._speechStart(t, 'lips');
      if (!speaking && this.speaking) this.lastSpeechEnd = t;
    }
    this.speaking = speaking;

    this.frames.push({ t, off, head: this.headSpeed, lip, act, asym, sp: speaking ? 1 : 0 });
    if (this.frames.length > 30 * 60 * 30) this.frames.splice(0, 30 * 60);
    if (t - this.lastTick > 250) { this.lastTick = t; this._tick(t); }
  }

  get isSpeaking() { return this.useAudio ? this.audioSpeaking : this.speaking; }

  _speechStart(t, src) {
    const q = this.cur;
    if (q && q.tSpeech == null && t > q.tAsk + 150) { q.tSpeech = t; q.latency = (t - q.tAsk) / 1000; q.latSrc = src; }
  }

  // ------------------------------------------------------------------ agregacija
  _range(arr, t0, t1) {
    let lo = 0, hi = arr.length;
    while (lo < hi) { const m = (lo + hi) >> 1; if (arr[m].t < t0) lo = m + 1; else hi = m; }
    const out = [];
    for (let i = lo; i < arr.length && arr[i].t <= t1; i++) out.push(arr[i]);
    return out;
  }
  _countT(arr, t0, t1) { let c = 0; for (let i = arr.length - 1; i >= 0; i--) { const t = arr[i].t ?? arr[i]; if (t < t0) break; if (t <= t1) c++; } return c; }

  hrAt(t0, t1) { return mean(this._range(this.hrs, t0, t1).filter((h) => h.q > 0.2).map((h) => h.bpm)); }

  voice(t0, t1) {
    const a = this._range(this.audio, t0, t1);
    if (a.length < 10) return {};
    const sp = a.filter((x) => x.sp);
    const f0 = sp.map((x) => x.f0).filter((x) => x > 60);
    // oklijevanje: pauze 0.35–2.5 s unutar govora, na 10 s govora
    let pauses = 0, inSp = false, lastEnd = 0, first = null;
    for (const x of a) {
      if (x.sp && !inSp) { inSp = true; if (first != null) { const g = x.t - lastEnd; if (g > 350 && g < 2500) pauses++; } first ??= x.t; }
      if (!x.sp && inSp) { inSp = false; lastEnd = x.t; }
    }
    const spSec = (sp.length / Math.max(1, a.length)) * (t1 - t0) / 1000;
    return {
      f0: f0.length > 8 ? f0.sort((x, y) => x - y)[f0.length >> 1] : null,
      db: sp.length > 5 ? mean(sp.map((x) => x.db)) : null,
      hes: spSec > 0.8 ? (pauses / spSec) * 10 : null,
    };
  }

  // metrike za proizvoljan interval
  aggregate(t0, t1, rateT0 = t0) {
    const fr = this._range(this.frames, t0, t1);
    const m = {};
    if (fr.length > 3) {
      m.gaze = mean(fr.map((f) => f.off));
      m.head = mean(fr.map((f) => f.head));
      m.lip = mean(fr.map((f) => f.lip));
      m.act = mean(fr.map((f) => f.act));
      m.asym = mean(fr.map((f) => f.asym));
    }
    const mins = Math.max(1 / 60, (t1 - rateT0) / 60000);
    m.blink = this._countT(this.blinks, rateT0, t1) / mins;
    const mic = this.events.filter((e) => e.kind === 'micro' && e.t >= rateT0 && e.t <= t1);
    m.micro = mic.reduce((s, e) => s + (e.leak || 1), 0) / Math.max(0.25, (t1 - rateT0) / 10000); // na 10 s
    m.hrAbs = this.hrAt(t0, t1);
    if (this.useAudio) {
      const v = this.voice(t0, t1);
      const B = this.base;
      if (v.f0 != null && B?.f0abs) m.f0 = v.f0 - B.f0abs.mean; else if (v.f0 != null) m.f0abs = v.f0;
      if (v.db != null && B?.dbabs) m.db = v.db - B.dbabs.mean;
      if (v.hes != null) m.hes = v.hes;
      m._f0 = v.f0; m._db = v.db;
    }
    return m;
  }

  z(key, v) {
    const c = CH[key];
    if (v == null || !Number.isFinite(v) || !c) return null;
    const b = this.base?.[key] || { mean: c.prior[0], sd: c.prior[1] };
    return (v - b.mean) / Math.max(b.sd, c.sdMin);
  }

  reaction(m, keys = CHANNELS.map((c) => c.key)) {
    let s = 0, w = 0;
    const z = {};
    for (const k of keys) {
      const zz = this.z(k, m[k]);
      if (zz == null) continue;
      z[k] = zz;
      const c = CH[k];
      s += clamp((c.two ? Math.abs(zz) * 0.85 : zz) - 0.5, 0, 4) * c.w; w += c.w;
    }
    return { score: w ? 100 * (1 - Math.exp(-s / w)) : 0, z };
  }

  _tick(t) {
    const m = this.aggregate(t - 6000, t, t - 20000);
    if (!this.calib) {
      this.autoSnaps.push({ t, ...m });
      while (this.autoSnaps.length && t - this.autoSnaps[0].t > AUTO_SPAN) this.autoSnaps.shift();
      if (this.autoSnaps.length >= AUTO_MIN && t - this.lastAuto > 8000) { this.lastAuto = t; this.autoBase = this._autoBase(t); }
    }
    // puls uživo: odstupanje od baze
    if (m.hrAbs != null) m.hr = m.hrAbs - (this.base?.hrabs?.mean ?? m.hrAbs);
    const keys = LIVE.filter((k) => k !== 'hr' || this.base?.hrabs);
    let { score, z } = this.reaction(m, keys);
    if (!this.base) score = 0; // dok se baza ne skupi, ne prikazuj proizvoljan broj
    this.live = { score, metrics: m, z };
    this.series.push({ t, score });
    if (this.series.length > 6000) this.series.shift();

    if (this.calib) {
      const c = this.calib;
      c.snaps.push(this.aggregate(t - 6000, t, t - 20000));
      if (c.prompts && t - c.lastPrompt > c.every) {
        c.lastPrompt = t;
        const p = c.prompts[c.pi++ % c.prompts.length];
        this.ask(p, 'C', t);
        this.onPrompt?.(p);
      }
      c.progress = (t - c.t0) / c.dur;
      if (t - c.t0 >= c.dur) this._finishCalib(t);
    }
    const q = this.cur;
    if (q) {
      const quiet = !this.isSpeaking && this.lastSpeechEnd > (q.tSpeech ?? Infinity);
      if (q.tSpeech != null && quiet && t - this.lastSpeechEnd > (q.type === 'C' ? 1300 : 2500)) this.finish(this.lastSpeechEnd + 500);
      else if (q.tSpeech == null && t - q.tAsk > 15000) this.finish(t);
    }
    // naknadno bodovanje: puls reaguje sa zakašnjenjem 5–10 s
    for (const x of this.questions) if (x.tEnd && !x.final && t > x.tEnd + 7000) { this._score(x, true); this.onQuestionDone?.(x); }
  }

  // ------------------------------------------------------------------ pitanja
  // type: 'R' relevantno, 'K' kontrolno, 'N' neutralno, 'C' kalibracija
  ask(text, type = 'R', t = performance.now()) {
    if (this.cur) this.finish(t);
    const num = type === 'C' ? null : this.questions.filter((x) => x.type !== 'C').length + 1;
    const q = { id: this.questions.length + 1, num, type, text: text || `Pitanje ${num}`, tAsk: t, tSpeech: null, latency: null, tEnd: null };
    this.questions.push(q);
    this.cur = q;
    return q;
  }

  finish(t = performance.now()) {
    const q = this.cur;
    if (!q) return null;
    this.cur = null;
    q.tEnd = Math.max(t, q.tAsk + 2000);
    this._score(q, false);
    if (q.type !== 'C') this.onQuestionDone?.(q);
    return q;
  }

  _score(q, final) {
    const t0 = q.tAsk, t1 = q.tEnd;
    const m = this.aggregate(t0, t1);
    // fazna reakcija pulsa: maksimum 2–14 s nakon pitanja minus 4 s prije pitanja
    const pre = this.hrAt(t0 - 4500, t0);
    const post = this._range(this.hrs, t0 + 2000, Math.min(t1 + 7000, t0 + 14000)).filter((h) => h.q > 0.2).map((h) => h.bpm);
    m.hr = pre != null && post.length >= 2 ? Math.max(...post) - pre : null;
    // usne se stisnu često odmah po završetku odgovora
    m.lip = this.aggregate(t0, t1 + 2000).lip;
    if (q.latency != null) m.latency = q.latency;
    q.metrics = m;
    const r = this.reaction(m);
    q.score = r.score; q.z = r.z;
    q.events = this.events.filter((e) => e.t >= t0 && e.t <= t1);
    q.final = final;
    this._compare();
  }

  // ESS-slično poređenje relevantnih i kontrolnih pitanja
  _compare() {
    const Ks = this.questions.filter((q) => q.type === 'K' && q.z);
    for (const q of this.questions) {
      if (!q.z || q.type === 'C') continue;
      if (q.type !== 'R' || !Ks.length) { q.ess = null; q.verdict = verdictReaction(q.score, !!this.base, q.type); continue; }
      // najbliža 2 kontrolna pitanja
      const near = [...Ks].sort((a, b) => Math.abs(a.tAsk - q.tAsk) - Math.abs(b.tAsk - q.tAsk)).slice(0, 2);
      let total = 0;
      const per = {};
      for (const c of CHANNELS) {
        if (!c.ess) continue;
        const zr = q.z[c.key];
        const zk = mean(near.map((k) => k.z[c.key]));
        if (zr == null || zk == null) continue;
        const a = c.two ? Math.abs(zr) : zr, b = c.two ? Math.abs(zk) : zk;
        const d = a - b;
        const s = d > 0.6 ? -1 : d < -0.6 ? 1 : 0;
        per[c.key] = s * c.ess;
        total += s * c.ess;
      }
      q.ess = { total, per, n: near.length };
      q.verdict = total <= -4 ? { level: 2, text: 'Znakovi obmane' } : total >= 3 ? { level: 0, text: 'Bez znakova obmane' } : { level: 1, text: 'Neodlučno' };
    }
  }

  // Automatska baza: medijana / MAD kliznih 6-sekundnih prozora zadnje ~3 min. Kratke reakcije
  // (stres na jedno pitanje) ne pomjeraju medijanu; dugotrajno stanje postaje nova "normala".
  _autoBase(t) {
    const S = this.autoSnaps;
    const b = { auto: true };
    for (const k of ['gaze', 'head', 'lip', 'act', 'asym', 'blink', 'micro']) {
      const r = robust(S.map((x) => x[k]), CH[k].sdMin);
      if (r && r.n >= 20) b[k] = r;
    }
    const t0 = S[0].t - 6000;
    const hrabs = robust(this._range(this.hrs, t0, t).filter((h) => h.q > 0.2).map((h) => h.bpm), 2);
    if (hrabs && hrabs.n >= 8) b.hrabs = hrabs;
    b.hr = { mean: 0, sd: 3 };
    if (this.useAudio) {
      const a = this._range(this.audio, t0, t).filter((x) => x.sp);
      const f = robust(a.filter((x) => x.f0 > 60).map((x) => x.f0), 5);
      if (f && f.n > 40) { b.f0abs = f; b.f0 = { mean: 0, sd: Math.max(CH.f0.sdMin, f.sd * 0.5) }; }
      const d = robust(a.map((x) => x.db), 1);
      if (d && d.n > 40) { b.dbabs = d; b.db = { mean: 0, sd: Math.max(CH.db.sdMin, d.sd * 0.6) }; }
    }
    this.autoSince ??= t;
    return b;
  }
  resetAuto() { this.autoBase = null; this.autoSnaps = []; this.autoSince = null; }

  // ------------------------------------------------------------------ kalibracija
  startCalibration(prompts, durMs = 45000, t = performance.now()) {
    this.baseline = null; this.neutral = null; this.gazeCenter = null;
    this.calib = { t0: t, dur: durMs, snaps: [], gaze: [], bs: {}, prompts, pi: 0, lastPrompt: -1e9, every: 7000, progress: 0 };
  }
  cancelCalibration() { this.calib = null; if (this.cur?.type === 'C') this.cur = null; }

  _finishCalib(t) {
    const c = this.calib;
    this.calib = null;
    if (this.cur?.type === 'C') this.finish(t);
    const snaps = c.snaps.slice(Math.floor(c.snaps.length * 0.15));
    const base = {};
    for (const k of ['gaze', 'head', 'lip', 'act', 'asym']) {
      const r = robust(snaps.map((s) => s[k]), CH[k].sdMin);
      if (r) base[k] = r;
    }
    const full = this.aggregate(c.t0, t);
    base.blink = { mean: full.blink, sd: Math.max(CH.blink.sdMin, Math.sqrt(Math.max(full.blink, 1) * 3)) };
    const cq = this.questions.filter((q) => q.type === 'C' && q.tAsk >= c.t0 && q.metrics);
    const micro = cq.map((q) => q.metrics.micro);
    base.micro = robust(micro.length >= 3 ? micro : [full.micro], CH.micro.sdMin);
    const lat = robust(cq.map((q) => q.latency), CH.latency.sdMin);
    if (lat && lat.n >= 2) base.latency = lat;
    const hrabs = robust(this._range(this.hrs, c.t0, t).filter((h) => h.q > 0.2).map((h) => h.bpm), 2);
    if (hrabs && hrabs.n >= 6) base.hrabs = hrabs;
    // fazne reakcije pulsa na neutralna pitanja = šum reakcije
    const hrr = cq.map((q) => q.metrics.hr).filter((x) => x != null);
    base.hr = hrr.length >= 2 ? robust(hrr, CH.hr.sdMin) : { mean: 0, sd: 3 };
    if (this.useAudio) {
      const v = this.voice(c.t0, t);
      const f0s = this._range(this.audio, c.t0, t).filter((x) => x.sp && x.f0 > 60).map((x) => x.f0);
      const f = robust(f0s, 5);
      if (f && f.n > 40) { base.f0abs = f; base.f0 = { mean: 0, sd: Math.max(CH.f0.sdMin, f.sd * 0.5) }; }
      const dbs = robust(this._range(this.audio, c.t0, t).filter((x) => x.sp).map((x) => x.db), 1);
      if (dbs && dbs.n > 40) { base.dbabs = dbs; base.db = { mean: 0, sd: Math.max(CH.db.sdMin, dbs.sd * 0.6) }; }
      const hes = robust(cq.map((q) => q.metrics.hes), CH.hes.sdMin);
      if (hes && hes.n >= 2) base.hes = hes; else if (v.hes != null) base.hes = { mean: v.hes, sd: 1 };
    }
    // neutralno lice
    const neutral = {};
    for (const [n, arr] of Object.entries(c.bs)) { const r = robust(arr, 0.02); if (r) neutral[n] = r; }
    this.neutral = neutral;
    // bazna aktivnost lica ponovo izračunata u odnosu na novo neutralno lice (blokovi od ~1 s)
    const names = UPPER.concat(LOWER).filter((n) => c.bs[n] && neutral[n]);
    const len = names.length ? Math.min(...names.map((n) => c.bs[n].length)) : 0;
    const blocks = [];
    for (let i0 = 0; i0 + 30 <= len; i0 += 30) {
      let s = 0;
      for (let i = i0; i < i0 + 30; i++) {
        let a = 0;
        for (const n of names) a += Math.max(0, (c.bs[n][i] - neutral[n].mean) / Math.max(0.03, neutral[n].sd) - 1.5);
        s += Math.min(3, a / names.length);
      }
      blocks.push(s / 30);
    }
    const ar = robust(blocks, CH.act.sdMin);
    if (ar && ar.n >= 5) base.act = ar;
    if (c.gaze.length > 20) {
      const ys = c.gaze.map((g) => g[0]).sort((a, b) => a - b), ps = c.gaze.map((g) => g[1]).sort((a, b) => a - b);
      this.gazeCenter = { y: ys[ys.length >> 1], p: ps[ps.length >> 1] };
      base.gazeCenter = this.gazeCenter;
    }
    base.neutral = neutral;
    base.earOpen = this.earOpen;
    base.t = Date.now();
    this.baseline = base;
    // ponovo izračunaj aktivnost lica u snimcima kalibracije nije potrebno: baza za 'act' je iz tekuće procjene
    this.onCalibDone?.(base);
  }

  loadBaseline(b) {
    if (!b) return;
    this.baseline = b;
    if (b.neutral) this.neutral = b.neutral;
    if (b.gazeCenter) this.gazeCenter = b.gazeCenter;
    if (b.earOpen) this.earOpen = b.earOpen;
  }
}

function earOf(lm, [p1, p2, p3, p4, p5, p6]) {
  const d = (a, b) => Math.hypot(lm[a].x - lm[b].x, lm[a].y - lm[b].y);
  return (d(p2, p6) + d(p3, p5)) / (2 * d(p1, p4) || 1);
}

export function verdictReaction(score, calibrated, type) {
  if (type === 'K') return { level: score < 35 ? 0 : 1, text: 'Kontrolno pitanje' };
  if (type === 'N') return { level: 0, text: 'Neutralno pitanje' };
  if (score < 35) return { level: 0, text: 'Slaba reakcija' };
  if (score < 60) return { level: 1, text: 'Umjerena reakcija' };
  return { level: 2, text: calibrated ? 'Jaka reakcija' : 'Jaka reakcija (bez kalibracije)' };
}
export const verdict = (score, calibrated) => verdictReaction(score, calibrated, 'R');

export const CALIB_PROMPTS = [
  'Kako se zoveš?',
  'Koji je danas dan u sedmici?',
  'Koje je boje nebo po vedrom danu?',
  'U kojem gradu živiš?',
  'Koliko je dva plus tri?',
  'Šta si danas jeo ili pio?',
  'Kako se zove tvoja ulica?',
];
