// Mikrofon: detekcija govora (precizna latencija), visina glasa (F0, YIN), jačina, i prepoznavanje
// govora preko Web Speech API (bosanski/hrvatski/srpski/engleski).

export class AudioAnalyzer {
  constructor() {
    this.ctx = null; this.an = null; this.timer = 0;
    this.floor = -60; this.speaking = false; this.above = 0; this.below = 0;
    this.db = -100; this.f0 = 0;
    this.onFrame = null; this.onSpeech = null;
  }
  get active() { return !!this.ctx; }

  async start(stream) {
    this.stop();
    const AC = window.AudioContext || window.webkitAudioContext;
    this.ctx = new AC();
    if (this.ctx.state === 'suspended') await this.ctx.resume().catch(() => {});
    const src = this.ctx.createMediaStreamSource(stream);
    this.an = this.ctx.createAnalyser();
    this.an.fftSize = 2048;
    src.connect(this.an);
    this.buf = new Float32Array(this.an.fftSize);
    this.sr = this.ctx.sampleRate;
    this.floor = -60; this.speaking = false; this.above = 0; this.below = 0;
    this.timer = setInterval(() => this._frame(), 25);
  }
  stop() { clearInterval(this.timer); this.ctx?.close().catch(() => {}); this.ctx = null; this.speaking = false; }

  _frame() {
    if (!this.ctx) return;
    const t = performance.now();
    this.an.getFloatTimeDomainData(this.buf);
    let s = 0;
    for (let i = 0; i < this.buf.length; i++) s += this.buf[i] * this.buf[i];
    const db = 10 * Math.log10(s / this.buf.length + 1e-12);
    this.db = db;
    // pod šuma: brzo dolje, sporo gore
    if (db < this.floor) this.floor += (db - this.floor) * 0.3;
    else if (!this.speaking) this.floor += (db - this.floor) * 0.004;
    const on = db > this.floor + 13, off = db < this.floor + 8;
    if (!this.speaking) {
      this.above = on ? this.above + 1 : 0;
      if (this.above >= 3) { this.speaking = true; this.below = 0; this.onSpeech?.(true, t - 75); }
    } else {
      this.below = off ? this.below + 1 : 0;
      if (this.below >= 12) { this.speaking = false; this.onSpeech?.(false, t - 300); }
    }
    this.f0 = this.speaking && db > this.floor + 10 ? yin(this.buf, this.sr) : 0;
    this.onFrame?.(t, { speaking: this.speaking, f0: this.f0, db });
  }
}

// YIN procjena osnovne frekvencije na signalu smanjenom 4x (brzo i na telefonu)
function yin(buf, sr) {
  const D = 4, n = Math.floor(buf.length / D);
  const x = new Float32Array(n);
  for (let i = 0; i < n; i++) x[i] = (buf[i * D] + buf[i * D + 1] + buf[i * D + 2] + buf[i * D + 3]) / 4;
  const fs = sr / D;
  const tMin = Math.floor(fs / 420), tMax = Math.min(Math.floor(fs / 65), (n >> 1) - 1);
  const W = n - tMax;
  const d = new Float32Array(tMax + 1);
  for (let tau = 1; tau <= tMax; tau++) {
    let s = 0;
    for (let i = 0; i < W; i++) { const v = x[i] - x[i + tau]; s += v * v; }
    d[tau] = s;
  }
  let run = 0, best = -1;
  const cm = new Float32Array(tMax + 1);
  cm[0] = 1;
  for (let tau = 1; tau <= tMax; tau++) { run += d[tau]; cm[tau] = (d[tau] * tau) / (run || 1); }
  for (let tau = tMin; tau <= tMax; tau++) {
    if (cm[tau] < 0.15) { while (tau + 1 <= tMax && cm[tau + 1] < cm[tau]) tau++; best = tau; break; }
  }
  if (best < 0) return 0;
  const a = cm[best - 1] ?? cm[best], b = cm[best], c = cm[best + 1] ?? cm[best];
  const den = a - 2 * b + c;
  const tt = best + (den ? (0.5 * (a - c)) / den : 0);
  return fs / tt;
}

// Jezici po redu pokušaja: ako preglednik (npr. Safari na iPhoneu) ne podržava bosanski,
// prelazi na najbliži jezik koji podržava.
const FALLBACK = {
  'bs-BA': ['bs-BA', 'hr-HR', 'sr-Latn-RS', 'sr-RS'],
  'hr-HR': ['hr-HR', 'bs-BA', 'sr-RS'],
  'sr-RS': ['sr-RS', 'sr-Latn-RS', 'hr-HR', 'bs-BA'],
  'en-US': ['en-US', 'en-GB'],
  'en-GB': ['en-GB', 'en-US'],
};
// Greške koje su normalne (tišina, prekid) i ne znače da prepoznavanje ne radi
const BENIGN = new Set(['no-speech', 'aborted']);
const FATAL = new Set(['not-allowed', 'service-not-allowed']);

// Prepoznavanje govora preglednika (Chrome/Edge: Google servis; Safari: Apple). Treba internet.
export class SpeechRec {
  constructor() {
    const SR = window.SpeechRecognition || window.webkitSpeechRecognition;
    this.SR = SR; this.rec = null; this.want = false; this.lang = 'bs-BA';
    this.onResult = null; this.onState = null;
    this.error = null;       // zadnja ozbiljna greška (prikazuje se korisniku)
    this.fatal = false;      // dozvola odbijena — nema smisla ponovo pokušavati
    this.running = false;    // sesija je aktivna
    this.audioOk = false;    // preglednik je stvarno dobio zvuk
    this.heard = 0;          // broj konačnih rezultata (dijagnostika)
    this.fails = 0;          // uzastopni neuspjesi (za backoff i otkrivanje sukoba mikrofona)
    this.langIdx = 0; this.usedLang = null;
    this.onConflict = null;  // poziva se kad izgleda da mikrofon drži neko drugi
  }
  get supported() { return !!this.SR; }
  get listening() { return this.want && !this.fatal; }

  start(lang) {
    if (!this.SR) return false;
    if (lang && lang !== this.lang) { this.lang = lang; this.langIdx = 0; }
    this.want = true; this.fatal = false; this.error = null; this.fails = 0;
    this._open();
    return true;
  }
  _langs() { return FALLBACK[this.lang] || [this.lang]; }
  _open() {
    clearTimeout(this._t);
    try { this.rec?.abort(); } catch { /* */ }
    const r = new this.SR();
    const langs = this._langs();
    r.lang = this.usedLang = langs[Math.min(this.langIdx, langs.length - 1)];
    r.continuous = true; r.interimResults = true; r.maxAlternatives = 3;
    let gotAudio = false, gotResult = false;
    r.onstart = () => { this.running = true; this.onState?.('start'); };
    r.onaudiostart = () => { gotAudio = true; this.audioOk = true; };
    r.onresult = (e) => {
      gotResult = true; this.fails = 0; this.error = null;
      for (let i = e.resultIndex; i < e.results.length; i++) {
        const res = e.results[i];
        const alts = Array.from(res, (a) => ({ text: a.transcript.trim(), conf: a.confidence || 0.8 }));
        if (res.isFinal) this.heard++;
        this.onResult?.({ text: alts[0].text, alts, final: res.isFinal, t: performance.now() });
      }
    };
    r.onerror = (e) => {
      const err = e.error;
      if (BENIGN.has(err)) return;
      if (err === 'language-not-supported' && this.langIdx < langs.length - 1) { this.langIdx++; this.error = null; return; }
      this.error = err;
      if (FATAL.has(err)) { this.fatal = true; this.want = false; }
      if (err === 'audio-capture') this.onConflict?.();
      this.onState?.('error', err);
    };
    r.onend = () => {
      this.running = false;
      // sesija bez zvuka = problem; sesija sa zvukom ali bez riječi = samo tišina
      if (!gotAudio) this.fails++; else if (gotResult) this.fails = 0;
      if (!gotAudio && this.want) { this.audioOk = false; if (this.fails >= 3 && !this.error) this.onConflict?.(); }
      this.onState?.('end');
      if (!this.want) return;
      // ponovo pokreni; ako stalno pada, sačekaj duže (da telefon ne pišti u petlji)
      const wait = this.fails < 3 ? 200 : Math.min(4000, 400 * this.fails);
      this._t = setTimeout(() => this.want && this._open(), wait);
    };
    this.rec = r;
    try { r.start(); } catch { /* već pokrenut */ }
  }
  stop() { this.want = false; clearTimeout(this._t); this.running = false; try { this.rec?.abort(); } catch { /* */ } }
}
