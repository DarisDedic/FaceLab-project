import { FaceLandmarker, FilesetResolver } from '../vendor/vision_bundle.mjs';
import { IDX, bsMap, headPose } from './face.js';
import { lipFeatures, MouthActivity, LipRecognizer, resample, classifyViseme, VISEMES, NF } from './lips.js';
import { Pulse, sampleSkin } from './pulse.js';
import { TruthAnalyzer, METRICS, EMOTIONS, CALIB_PROMPTS, verdict } from './truth.js';

{
  const $ = (id) => document.getElementById(id);
  const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  const store = {
    get(k, d) { try { const v = localStorage.getItem('facelab.' + k); return v ? JSON.parse(v) : d; } catch { return d; } },
    set(k, v) { try { localStorage.setItem('facelab.' + k, JSON.stringify(v)); } catch { /* pun ili blokiran */ } },
  };

  const video = $('video'), overlay = $('overlay'), octx = overlay.getContext('2d');
  const ana = document.createElement('canvas'), actx = ana.getContext('2d', { willReadFrequently: true });

  let landmarker = null, running = false, lastVT = -1, stream = null;
  let fpsT = performance.now(), fpsN = 0, fps = 0;
  let lastUi = 0, lastFace = null;

  const cfg = Object.assign({ pause: 380, sens: 1, micro: 0.16, gaze: 14, mesh: false, mirror: true, roi: true }, store.get('cfg', {}));
  const mouth = new MouthActivity({ pauseMs: cfg.pause, sensitivity: cfg.sens });
  const rec = new LipRecognizer();
  const pulse = new Pulse();
  const truth = new TruthAnalyzer();
  truth.microThr = cfg.micro; truth.offThr = cfg.gaze;

  try { const v = store.get('vocab', null); if (v) rec.load(v); } catch { /* stari format */ }
  const savedBase = store.get('baseline', null);
  if (savedBase) truth.baseline = savedBase;

  let rest = null, restN = 0;
  let curViseme = 'sil', vHist = [], visemeSeq = [];
  let recState = null; // {word, phase, t}
  const txWords = []; // {text, conf, kind}
  let lastSegEnd = 0;

  // ------------------------------------------------------------------ model
  async function loadModel() {
    setStatus('busy', 'Učitavam model lica (~4 MB, lokalno)…');
    const fs = await FilesetResolver.forVisionTasks(new URL('../vendor/wasm', import.meta.url).href);
    const opts = (delegate) => ({
      baseOptions: { modelAssetPath: new URL('../vendor/face_landmarker.task', import.meta.url).href, delegate },
      runningMode: 'VIDEO', numFaces: 1,
      outputFaceBlendshapes: true, outputFacialTransformationMatrixes: true,
      minFaceDetectionConfidence: 0.5, minFacePresenceConfidence: 0.5, minTrackingConfidence: 0.5,
    });
    try { landmarker = await FaceLandmarker.createFromOptions(fs, opts('GPU')); }
    catch (e) { console.warn('GPU nije dostupan, koristim CPU', e); landmarker = await FaceLandmarker.createFromOptions(fs, opts('CPU')); }
    setStatus('ok', 'Model spreman. Pokreni kameru ili učitaj video.');
    $('btnCam').disabled = false;
    listCams();
  }

  function setStatus(kind, text) {
    const s = $('status');
    s.querySelector('i').className = kind;
    s.querySelector('span').textContent = text;
  }

  async function listCams() {
    try {
      const devs = (await navigator.mediaDevices.enumerateDevices()).filter((d) => d.kind === 'videoinput');
      const sel = $('cam'), cur = sel.value;
      sel.innerHTML = '<option value="">Zadana kamera</option>' + devs.map((d, i) => `<option value="${esc(d.deviceId)}">${esc(d.label || 'Kamera ' + (i + 1))}</option>`).join('');
      sel.value = cur;
    } catch { /* nema dozvole */ }
  }

  async function startCamera() {
    stopSource();
    try {
      const id = $('cam').value;
      stream = await navigator.mediaDevices.getUserMedia({ audio: false, video: { deviceId: id ? { exact: id } : undefined, facingMode: id ? undefined : 'user', width: { ideal: 1280 }, height: { ideal: 720 }, frameRate: { ideal: 30 } } });
      video.srcObject = stream;
      await video.play();
      setMirror(cfg.mirror);
      begin('Kamera');
      listCams();
    } catch (e) {
      setStatus('err', 'Kamera nije dostupna: ' + (e.name === 'NotAllowedError' ? 'dozvola odbijena. Dozvoli kameru u pregledniku.' : e.message));
    }
  }

  function startFile(file) {
    stopSource();
    video.srcObject = null;
    video.src = URL.createObjectURL(file);
    video.loop = true;
    video.play().then(() => { setMirror(false); begin('Video: ' + file.name); });
  }

  function stopSource() {
    if (stream) { stream.getTracks().forEach((t) => t.stop()); stream = null; }
    if (video.src) { URL.revokeObjectURL(video.src); video.removeAttribute('src'); }
  }

  function begin(label) {
    $('empty').hidden = true;
    const fit = () => { if (video.videoWidth) $('frame').style.aspectRatio = `${video.videoWidth} / ${video.videoHeight}`; };
    fit(); video.onresize = fit;
    mouth.reset(); pulse.reset(); rest = null; restN = 0;
    setStatus('ok', label + ' — analiza u toku.');
    if (!running) { running = true; requestAnimationFrame(loop); }
  }

  function setMirror(on) { $('frame').classList.toggle('mirror', on); }

  // ------------------------------------------------------------------ petlja
  function loop() {
    if (!running) return;
    requestAnimationFrame(loop);
    if (!landmarker || video.readyState < 2 || video.currentTime === lastVT) return;
    lastVT = video.currentTime;
    const t = performance.now();
    let res;
    try { res = landmarker.detectForVideo(video, t); } catch (e) { console.error(e); return; }
    fpsN++;
    if (t - fpsT > 1000) { fps = (fpsN * 1000) / (t - fpsT); fpsN = 0; fpsT = t; }
    process(t, res);
  }

  function process(t, res) {
    const W = video.videoWidth, H = video.videoHeight;
    if (overlay.width !== W || overlay.height !== H) { overlay.width = W; overlay.height = H; }
    const lm = res.faceLandmarks?.[0];
    octx.clearRect(0, 0, W, H);
    if (!lm) {
      lastFace = null;
      if (t - lastUi > 150) { lastUi = t; setChip('hudFace', 'Lice nije u kadru', 'warn'); setChip('hudFps', fps.toFixed(0) + ' fps'); }
      return;
    }
    const bs = bsMap(res.faceBlendshapes?.[0]?.categories);
    const pose = headPose(res.facialTransformationMatrixes?.[0]);

    // puls: uzorak boje kože
    const aw = Math.min(480, W), ah = Math.round((H * aw) / W);
    if (ana.width !== aw) { ana.width = aw; ana.height = ah; }
    actx.drawImage(video, 0, 0, aw, ah);
    const skin = sampleSkin(actx, lm, aw, ah);
    pulse.push(t, skin.rgb);

    // usne
    const f = lipFeatures(lm, bs, W, H);
    const speaking = mouth.push(t, f);
    if (!speaking && t - mouth.lastActive > 800) {
      if (!rest) rest = Float32Array.from(f);
      else for (let i = 0; i < NF; i++) rest[i] += (f[i] - rest[i]) * 0.05;
      restN++;
    }
    const v = classifyViseme(f, rest, speaking);
    vHist.push(v); if (vHist.length > 4) vHist.shift();
    const maj = majority(vHist);
    if (maj !== curViseme) {
      curViseme = maj;
      if (maj !== 'sil') pushViseme(maj);
      else if (visemeSeq.length && visemeSeq[visemeSeq.length - 1] !== '|') pushViseme('|');
    }

    // analiza iskaza
    const hr = pulse.quality > 0.2 ? pulse.bpm : null;
    truth.frame(t, bs, pose, speaking, hr);

    lastFace = { lm, bs, pose, f, speaking, skin, W, H };
    draw(lm, W, H, speaking, skin, aw, ah);

    if (t - lastUi > 110) { lastUi = t; ui(t); }
  }

  function majority(a) {
    const c = {};
    let best = a[a.length - 1], bn = 0;
    for (const x of a) { c[x] = (c[x] || 0) + 1; if (c[x] > bn) { bn = c[x]; best = x; } }
    return best;
  }

  // ------------------------------------------------------------------ crtanje
  function path(lm, idx, W, H, close = true) {
    octx.beginPath();
    idx.forEach((i, k) => { const p = lm[i]; k ? octx.lineTo(p.x * W, p.y * H) : octx.moveTo(p.x * W, p.y * H); });
    if (close) octx.closePath();
  }
  function draw(lm, W, H, speaking, skin, aw, ah) {
    const s = W / 640;
    octx.lineJoin = 'round';
    if (cfg.mesh) {
      octx.fillStyle = 'rgba(242,242,242,.55)';
      for (let i = 0; i < 468; i++) { const p = lm[i]; octx.fillRect(p.x * W - s, p.y * H - s, 2 * s, 2 * s); }
    }
    octx.strokeStyle = 'rgba(242,242,242,.35)'; octx.lineWidth = 1.2 * s;
    path(lm, IDX.oval, W, H); octx.stroke();
    octx.strokeStyle = 'rgba(242,242,242,.8)'; octx.lineWidth = 1.5 * s;
    for (const k of ['eyeL', 'eyeR']) { path(lm, IDX[k], W, H); octx.stroke(); }
    for (const k of ['browL', 'browR']) { path(lm, IDX[k], W, H, false); octx.stroke(); }
    // zjenice
    octx.fillStyle = '#b8f5d0';
    for (const i of [IDX.irisL, IDX.irisR]) { const p = lm[i]; if (p) { octx.beginPath(); octx.arc(p.x * W, p.y * H, 3 * s, 0, 7); octx.fill(); } }
    // usne
    octx.lineWidth = 3 * s; octx.strokeStyle = '#b8f5d0';
    path(lm, IDX.lipsOuter, W, H); octx.stroke();
    path(lm, IDX.lipsInner, W, H);
    octx.fillStyle = speaking ? 'rgba(184,245,208,.35)' : 'rgba(184,245,208,.08)'; octx.fill();
    octx.lineWidth = 1.5 * s; octx.stroke();
    // zone za puls
    if (cfg.roi && skin?.rois) {
      octx.setLineDash([5 * s, 5 * s]); octx.strokeStyle = 'rgba(255,107,91,.85)'; octx.lineWidth = 1.5 * s;
      const kx = W / aw, ky = H / ah;
      for (const [x, y, w, h] of skin.rois) octx.strokeRect(x * kx, y * ky, w * kx, h * ky);
      octx.setLineDash([]);
    }
    // smjer pogleda
    const g = truth.gaze, nose = lm[1];
    if (g && nose) {
      const k = 3.2 * s;
      octx.strokeStyle = 'rgba(242,242,242,.9)'; octx.lineWidth = 2 * s;
      octx.beginPath(); octx.moveTo(nose.x * W, nose.y * H);
      octx.lineTo(nose.x * W - g.y * k * (cfg.mirror ? 1 : 1), nose.y * H - g.p * k); octx.stroke();
    }
  }

  // ------------------------------------------------------------------ vizemi i transkript
  function pushViseme(v) {
    visemeSeq.push(v);
    if (visemeSeq.length > 60) visemeSeq.shift();
    const el = $('visemes');
    const span = document.createElement('span');
    if (v === '|') { span.className = 'gap'; span.textContent = '/'; }
    else { span.className = v; span.textContent = VISEMES[v].label; span.title = VISEMES[v].name; }
    el.appendChild(span);
    while (el.children.length > 40) el.firstChild.remove();
  }

  function renderTx() {
    const el = $('transcript');
    if (!txWords.length) { el.innerHTML = '<span class="ph">Ovdje se pojavljuje pročitani tekst.</span>'; return; }
    el.innerHTML = txWords.slice(-60).map((w, i, a) => {
      if (w.kind === 'br') return '<br>';
      const cls = ['w', w.kind === 'unk' ? 'unk' : '', w.conf < 0.5 ? 'lo' : '', i === a.length - 1 ? 'new' : ''].join(' ');
      const txt = w.kind === 'vz' ? `<span class="vz">[${esc(w.text)}]</span>` : esc(w.text);
      return `<span class="${cls}" title="${w.conf != null ? 'pouzdanost ' + Math.round(w.conf * 100) + '%' : ''}">${txt}</span>`;
    }).join(' ');
  }

  mouth.onSegment = (seg) => {
    const seq = resample(seg.frames);
    if (recState?.phase === 'listen') { saveSample(seq); return; }
    if (recState) return; // odbrojavanje u toku
    if (seg.t0 - lastSegEnd > 2500 && txWords.length && txWords[txWords.length - 1].kind !== 'br') txWords.push({ kind: 'br' });
    lastSegEnd = seg.t1;
    if (!rec.templates.length) {
      const vz = visemesBetween();
      if (vz) txWords.push({ text: vz, kind: 'vz', conf: 1 });
      renderTx();
      return;
    }
    const r = rec.recognize(seq);
    for (const w of r.words) txWords.push({ text: w.word === '?' ? '…' : w.word, conf: w.conf, kind: w.word === '?' ? 'unk' : 'w' });
    renderTx();
    showRank(r);
  };

  function visemesBetween() {
    // vizemi zadnjeg iskaza (od zadnjeg separatora)
    const s = visemeSeq.join(' ').split('|').map((x) => x.trim()).filter(Boolean);
    const last = s[s.length - 1];
    return last ? last.split(' ').map((v) => VISEMES[v]?.label.split('/')[0] || v).join('·') : '';
  }

  function showRank(r) {
    $('result').hidden = false;
    const top = r.ranked.slice(0, 4);
    $('rank').innerHTML = (r.multi ? `<p class="note">Prepoznat niz: <b>${esc(r.words.map((w) => w.word).join(' '))}</b></p>` : '') +
      (r.rejected ? '<p class="note">Nije dovoljno slično nijednoj naučenoj riječi — prikazano kao „…“.</p>' : '') +
      top.map((x) => `<div class="rank"><b>${esc(x.word)}</b><span><i style="width:${Math.round(x.conf * 100)}%"></i></span><em>${Math.round(x.conf * 100)}%</em></div>`).join('');
  }

  // ------------------------------------------------------------------ snimanje rječnika
  function startRecord(word) {
    word = (word || '').trim().toLowerCase();
    if (!word) { toast('Upiši riječ koju želiš snimiti.'); $('word').focus(); return; }
    if (!lastFace) { toast('Prvo pokreni kameru — lice mora biti u kadru.'); return; }
    recState = { word, phase: 'count', t: performance.now() };
    let n = 3;
    const tick = () => {
      if (!recState) return;
      if (n > 0) { banner(`<span class="count">${n}</span><small>pripremi se da izgovoriš: <b>${esc(word)}</b></small>`); n--; setTimeout(tick, 700); }
      else {
        recState.phase = 'listen'; recState.t = performance.now();
        mouth.reset();
        banner(`${esc(word)}<small>izgovori sada…</small>`);
        recState.timer = setTimeout(() => { if (recState?.phase === 'listen') { recState = null; banner(null); toast('Nije detektovan pokret usana. Pokušaj ponovo, malo jasnije.'); } }, 5000);
      }
    };
    tick();
  }

  function saveSample(seq) {
    clearTimeout(recState.timer);
    const w = recState.word;
    recState = null;
    banner(null);
    if (seq.length < 6) { toast('Prekratko — pokušaj ponovo.'); return; }
    rec.add(w, seq);
    persistVocab();
    renderVocab();
    const n = rec.templates.filter((t) => t.word === w).length;
    toast(`Snimljeno: „${w}“ (${n}. primjer)${n < 3 ? ' — snimi još ' + (3 - n) : ''}`);
  }

  function persistVocab() { store.set('vocab', rec.toJSON()); }

  function renderVocab() {
    const words = rec.words;
    const el = $('vocab');
    if (!words.length) { el.innerHTML = '<li class="empty-v">Rječnik je prazan. Dok ne dodaš riječi, transkript prikazuje vizeme (oblike usta).</li>'; return; }
    el.innerHTML = words.map((w) => {
      const n = rec.templates.filter((t) => t.word === w).length;
      const dots = Array.from({ length: Math.max(5, n) }, (_, i) => `<i class="${i < n ? 'f' : ''}"></i>`).join('');
      return `<li><b>${esc(w)}</b><span class="dots" title="${n} primjera">${dots}</span><button data-act="more" data-w="${esc(w)}">+ primjer</button><button data-act="del" data-w="${esc(w)}" aria-label="Obriši ${esc(w)}">Obriši</button></li>`;
    }).join('');
  }

  const QUICK = ['da', 'ne', 'zdravo', 'hvala', 'molim', 'jedan', 'dva', 'tri', 'voda', 'pomoć', 'stop', 'dobro'];
  $('quick').innerHTML = QUICK.map((w) => `<button type="button" data-w="${w}">${w}</button>`).join('');

  // ------------------------------------------------------------------ UI osvježavanje
  function setChip(id, text, cls = '') { const e = $(id); e.textContent = text; e.className = 'chip ' + cls; }
  function pct(e, v) { $(e).style.width = Math.max(0, Math.min(100, v * 100)) + '%'; }

  function ui(t) {
    const F = lastFace;
    setChip('hudFps', fps.toFixed(0) + ' fps');
    if (!F) return;
    setChip('hudFace', 'Lice praćeno', 'on');
    setChip('hudSpeak', F.speaking ? 'Govori' : 'Tišina', F.speaking ? 'on' : '');
    if (F.pose) setChip('hudPose', `Glava ${F.pose.yaw.toFixed(0)}° / ${F.pose.pitch.toFixed(0)}°`);
    const vv = VISEMES[curViseme];
    $('vBig').textContent = vv.label;
    $('vName').textContent = vv.name;
    const f = F.f;
    pct('barOpen', f[0] / 0.35); pct('barWide', (f[2] - 0.6) / 0.5);
    pct('barRound', Math.max(f[12], f[13])); pct('barMotion', mouth.energy / (mouth.threshold * 2.5));
    $('mouthInfo').textContent = `Otvor usta ${(f[0] * 100).toFixed(0)} · energija pokreta ${mouth.energy.toFixed(2)} (prag ${mouth.threshold.toFixed(2)})`;

    // detektor
    const L = truth.live;
    const v = verdict(L.score, !!truth.baseline);
    $('gNum').textContent = Math.round(L.score);
    $('gauge').dataset.level = v.level;
    $('gVerdict').textContent = v.text;
    renderMetrics(L);
    renderPulse();
    renderEmotions();
    drawSpark();
    if (truth.calib) {
      $('calProg').hidden = false;
      $('calProg').firstElementChild.style.width = Math.min(100, truth.calib.progress * 100) + '%';
    }
    const q = truth.cur;
    $('qState').textContent = q ? (q.calib ? 'Kalibracija: ' : 'Aktivno: ') + `„${q.text}“ — ` + (q.latency != null ? `odgovor počeo nakon ${q.latency.toFixed(2)} s` : `čekam odgovor… ${((t - q.tAsk) / 1000).toFixed(1)} s`) : 'Nema aktivnog pitanja.';
    if (t - lastTimeline > 500) { lastTimeline = t; drawTimeline(); }
  }
  let lastTimeline = 0;

  function renderMetrics(L) {
    const rows = METRICS.map((m) => {
      let v = L.metrics[m.key];
      if (m.key === 'latency') v = truth.cur?.latency ?? truth.questions.filter((q) => q.latency != null).at(-1)?.latency;
      const z = m.key === 'latency' && v != null ? truth.score({ latency: v }).z.latency : L.z[m.key];
      const b = truth.baseline?.[m.key];
      const has = v != null && !Number.isNaN(v);
      // z skala: -1 .. +3 => 0..100%, nula na 25%
      const pos = (zz) => Math.max(0, Math.min(100, ((zz + 1) / 4) * 100));
      let bar = '';
      if (has && z != null) {
        const a = pos(0), c = pos(z);
        bar = `<i class="${z > 2 ? 'hi' : z < 0 ? 'neg' : ''}" style="left:${Math.min(a, c)}%;width:${Math.max(1.5, Math.abs(c - a))}%"></i>`;
      }
      const title = b ? `baza ${m.fmt(b.mean)}${m.unit === '%' ? '%' : ''} ± ${m.fmt(b.sd)}` : 'bez kalibracije';
      return `<div class="m" title="${title}"><span>${m.label}</span><b>${has ? m.fmt(v) : '—'}<small>${m.unit}</small></b><div class="zbar">${bar}</div></div>`;
    });
    $('metrics').innerHTML = rows.join('');
  }

  function renderPulse() {
    const q = pulse.quality;
    $('bpm').textContent = pulse.bpm ? Math.round(pulse.bpm) : '—';
    $('bpm').parentElement.classList.toggle('low', q < 0.2);
    $('pq').textContent = pulse.samples.length < 180 ? 'skupljam signal… (miruj ~8 s)' : `kvalitet signala ${Math.round(q * 100)}%` + (q < 0.2 ? ' — premalo svjetla ili previše pokreta' : '');
    const c = $('pwave'), w = c.clientWidth, h = c.height, x = c.getContext('2d');
    if (c.width !== w) c.width = w;
    x.clearRect(0, 0, w, h);
    const a = pulse.wave;
    if (a.length < 10) return;
    let mn = Infinity, mx = -Infinity;
    for (const v of a) { mn = Math.min(mn, v); mx = Math.max(mx, v); }
    x.strokeStyle = getComputedStyle(document.body).color; x.lineWidth = 2;
    x.beginPath();
    a.forEach((v, i) => { const X = (i / (a.length - 1)) * w, Y = h - 4 - ((v - mn) / (mx - mn || 1)) * (h - 8); i ? x.lineTo(X, Y) : x.moveTo(X, Y); });
    x.stroke();
  }

  const flash = {};
  function renderEmotions() {
    const el = $('emoBars');
    if (!el.children.length) el.innerHTML = EMOTIONS.map((e) => `<div class="emorow" id="emo-${e.key}"><span class="lbl">${e.label}</span><span><i></i></span></div>`).join('');
    const now = performance.now();
    for (const e of EMOTIONS) {
      const row = $('emo-' + e.key);
      const v = Math.max(0, (truth.emo[e.key] || 0) - (truth.emoBase[e.key] || 0) * 0.5);
      row.querySelector('i').style.width = Math.min(100, v * 160) + '%';
      row.classList.toggle('flash', (flash[e.key] || 0) > now);
    }
    const s = truth.smile;
    $('smile').textContent = s.level > 0.3 ? (s.genuine ? 'Osmijeh: iskren (Duchenne — uključene oči)' : 'Osmijeh: socijalni (bez očiju)') : 'Osmijeh —';
  }

  const EMO_LABEL = Object.fromEntries(EMOTIONS.map((e) => [e.key, e.label]));
  truth.onEvent = (ev) => {
    if (ev.kind !== 'micro') return;
    flash[ev.ch] = performance.now() + 600;
    const el = $('events');
    if (el.firstElementChild?.classList.contains('muted')) el.innerHTML = '';
    const li = document.createElement('li');
    const q = truth.cur && !truth.cur.calib ? ` · P${truth.cur.num}` : '';
    li.innerHTML = `<b>${esc(EMO_LABEL[ev.ch])}</b><span>${Math.round(ev.dur)} ms · jačina ${(ev.peak * 100).toFixed(0)}${q}</span><time>${clock()}</time>`;
    el.prepend(li);
    while (el.children.length > 30) el.lastChild.remove();
  };

  function clock() { const d = new Date(); return d.toLocaleTimeString('bs', { hour: '2-digit', minute: '2-digit', second: '2-digit' }); }

  function drawSpark() {
    const c = $('spark'), w = c.clientWidth, h = c.height, x = c.getContext('2d');
    if (c.width !== w) c.width = w;
    x.clearRect(0, 0, w, h);
    const s = truth.series.slice(-240);
    if (s.length < 2) return;
    x.strokeStyle = 'currentColor';
    x.strokeStyle = getComputedStyle($('gauge')).color; x.lineWidth = 2;
    x.beginPath();
    s.forEach((p, i) => { const X = (i / 239) * w, Y = h - 2 - (p.score / 100) * (h - 4); i ? x.lineTo(X, Y) : x.moveTo(X, Y); });
    x.stroke();
  }

  function drawTimeline() {
    const c = $('timeline'), w = c.clientWidth, h = 150, x = c.getContext('2d');
    const dpr = devicePixelRatio || 1;
    if (c.width !== Math.round(w * dpr)) { c.width = Math.round(w * dpr); c.height = h * dpr; }
    x.setTransform(dpr, 0, 0, dpr, 0, 0);
    x.clearRect(0, 0, w, h);
    const s = truth.series;
    const ink = getComputedStyle(document.body).color;
    x.font = '12px Inter, sans-serif'; x.fillStyle = ink; x.globalAlpha = 0.55;
    if (s.length < 2) { x.fillText('Vremenska linija indeksa stresa pojaviće se kad analiza počne.', 12, 24); x.globalAlpha = 1; return; }
    const t0 = s[0].t, t1 = s[s.length - 1].t, span = Math.max(10000, t1 - t0);
    const X = (t) => 36 + ((t - t0) / span) * (w - 46), Y = (v) => h - 22 - (v / 100) * (h - 40);
    // zone
    for (const [v, lab] of [[35, '35'], [60, '60'], [100, '100']]) { x.globalAlpha = 0.25; x.fillRect(36, Y(v), w - 46, 1); x.globalAlpha = 0.6; x.fillText(lab, 6, Y(v) + 4); }
    // pitanja
    for (const q of truth.questions) {
      const a = X(Math.max(q.tAsk, t0)), b = X(q.tEnd ?? t1);
      if (b < 36) continue;
      x.globalAlpha = q.calib ? 0.08 : 0.16; x.fillStyle = q.calib ? ink : '#2fd17a';
      x.fillRect(a, 8, Math.max(2, b - a), h - 30);
      x.globalAlpha = 0.8; x.fillStyle = ink;
      if (!q.calib) x.fillText('P' + q.num, a + 3, 20);
    }
    // mikroizrazi
    x.fillStyle = '#ff6b5b'; x.globalAlpha = 0.9;
    for (const e of truth.events) if (e.kind === 'micro' && e.t >= t0) x.fillRect(X(e.t) - 1, h - 20, 2, 8);
    // linija
    x.globalAlpha = 1; x.strokeStyle = ink; x.lineWidth = 2; x.beginPath();
    s.forEach((p, i) => { i ? x.lineTo(X(p.t), Y(p.score)) : x.moveTo(X(p.t), Y(p.score)); });
    x.stroke();
    x.fillStyle = ink; x.globalAlpha = 0.6;
    x.fillText(`${Math.round(span / 1000)} s`, w - 40, h - 4);
    x.globalAlpha = 1;
  }

  // ------------------------------------------------------------------ pitanja
  function ask(text) {
    if (!lastFace) { toast('Pokreni kameru — lice mora biti u kadru.'); return; }
    if (truth.calib) { toast('Sačekaj kraj kalibracije.'); return; }
    const q = truth.ask(text || $('qText').value.trim());
    $('qText').value = '';
    showPrompt(q.text);
    renderTable();
  }
  let promptTimer = 0;
  function showPrompt(text, ms = 6000) {
    const p = $('prompt');
    p.textContent = text; p.hidden = false;
    clearTimeout(promptTimer);
    promptTimer = setTimeout(() => { p.hidden = true; }, ms);
  }
  truth.onPrompt = (p) => showPrompt(p, 6000);
  truth.onQuestionDone = () => { renderTable(); drawTimeline(); };
  truth.onCalibDone = (b) => {
    store.set('baseline', b);
    $('calProg').hidden = true;
    $('btnCalib').textContent = 'Ponovi kalibraciju';
    $('prompt').hidden = true;
    updateCal();
    toast('Kalibracija gotova. Sada postavljaj pitanja (Space).');
  };

  function updateCal() {
    const b = truth.baseline;
    $('gCal').textContent = b ? `Kalibrisano ${new Date(b.t).toLocaleString('bs')}${b.latency ? ` · latencija baze ${b.latency.mean.toFixed(2)} s` : ''}` : 'Nije kalibrisano — koriste se prosjeci populacije.';
  }

  function startCalib() {
    if (!lastFace) { toast('Pokreni kameru — lice mora biti u kadru.'); return; }
    if (truth.calib) { truth.cancelCalibration(); $('calProg').hidden = true; $('btnCalib').innerHTML = 'Kalibracija 45 s <kbd>C</kbd>'; $('prompt').hidden = true; return; }
    truth.startCalibration(CALIB_PROMPTS, 45000);
    $('btnCalib').textContent = 'Prekini kalibraciju';
    toast('Kalibracija: opušteno i iskreno odgovaraj naglas na pitanja na ekranu.');
  }

  let nextQ = 0;
  function askNextFromList() {
    const list = $('qList').value.split('\n').map((s) => s.trim()).filter(Boolean);
    if (!list.length) { toast('Lista pitanja je prazna.'); return; }
    ask(list[nextQ++ % list.length]);
  }

  function fmtZ(q, k, d) { const v = q.metrics?.[k]; if (v == null || Number.isNaN(v)) return '—'; const z = q.z?.[k]; return `${d.fmt(v)}${d.unit === '%' ? '%' : ''}${z != null ? ` <span class="muted small">(${z >= 0 ? '+' : ''}${z.toFixed(1)}σ)</span>` : ''}`; }

  function renderTable() {
    const qs = truth.questions.filter((q) => !q.calib);
    const tb = $('qtable').tBodies[0];
    if (!qs.length) { tb.innerHTML = '<tr class="emptyrow"><td colspan="9">Postavi pitanje (Space) — svaki odgovor se ovdje boduje u odnosu na bazu.</td></tr>'; return; }
    const D = Object.fromEntries(METRICS.map((m) => [m.key, m]));
    tb.innerHTML = qs.map((q) => {
      if (q.score == null) return `<tr><td>P${q.num}</td><td class="q">${esc(q.text)}</td><td colspan="7" class="muted">u toku…</td></tr>`;
      const micro = q.events.filter((e) => e.kind === 'micro');
      return `<tr><td>P${q.num}</td><td class="q">${esc(q.text)}</td><td>${q.latency != null ? fmtZ(q, 'latency', D.latency) : 'bez odgovora'}</td><td>${fmtZ(q, 'hr', D.hr)}</td><td>${fmtZ(q, 'blink', D.blink)}</td><td>${fmtZ(q, 'gaze', D.gaze)}</td><td>${micro.length}${micro.length ? ` <span class="muted small">${esc([...new Set(micro.map((e) => EMO_LABEL[e.ch]))].join(', '))}</span>` : ''}</td><td><b>${Math.round(q.score)}</b></td><td><span class="pill l${q.verdict.level}">${esc(q.verdict.text)}</span></td></tr>`;
    }).join('');
  }

  // ------------------------------------------------------------------ izvoz
  function download(name, text, type) {
    const a = document.createElement('a');
    a.href = URL.createObjectURL(new Blob([text], { type }));
    a.download = name; document.body.appendChild(a); a.click(); a.remove();
    setTimeout(() => URL.revokeObjectURL(a.href), 2000);
  }
  function sessionData() {
    return {
      created: new Date().toISOString(), baseline: truth.baseline,
      questions: truth.questions.filter((q) => !q.calib).map((q) => ({ id: q.num, text: q.text, latency: q.latency, score: q.score, verdict: q.verdict?.text, metrics: q.metrics, z: q.z, microexpressions: (q.events || []).filter((e) => e.kind === 'micro').map((e) => ({ emotion: EMO_LABEL[e.ch], ms: Math.round(e.dur) })) })),
      transcript: txWords.filter((w) => w.kind !== 'br').map((w) => w.text).join(' '),
    };
  }
  function csv() {
    const head = ['id', 'pitanje', 'latencija_s', 'puls_bpm', 'treptanje_min', 'pogled_pct', 'pokreti_glave', 'stiskanje_usana', 'napetost', 'asimetrija', 'mikroizrazi', 'indeks', 'ocjena'];
    const r = sessionData().questions.map((q) => [q.id, q.text, q.latency?.toFixed(2), q.metrics?.hr?.toFixed(1), q.metrics?.blink?.toFixed(1), q.metrics?.gaze != null ? (q.metrics.gaze * 100).toFixed(0) : '', q.metrics?.head?.toFixed(1), q.metrics?.lip?.toFixed(3), q.metrics?.tension?.toFixed(3), q.metrics?.asym?.toFixed(3), q.microexpressions.length, q.score?.toFixed(0), q.verdict]);
    return [head, ...r].map((row) => row.map((v) => `"${String(v ?? '').replace(/"/g, '""')}"`).join(',')).join('\n');
  }

  let toastT = 0;
  function toast(msg) { const t = $('toast'); t.textContent = msg; t.hidden = false; clearTimeout(toastT); toastT = setTimeout(() => (t.hidden = true), 3200); }
  function banner(html) { const b = $('banner'); if (!html) { b.hidden = true; return; } b.innerHTML = `<div>${html}</div>`; b.hidden = false; }

  // ------------------------------------------------------------------ događaji
  $('btnCam').onclick = startCamera;
  $('cam').onchange = () => { if (stream) startCamera(); };
  $('file').onchange = (e) => { const f = e.target.files[0]; if (f) startFile(f); e.target.value = ''; };
  document.querySelectorAll('.tabs button').forEach((b) => b.onclick = () => {
    document.querySelectorAll('.tabs button').forEach((x) => x.setAttribute('aria-selected', x === b));
    for (const id of ['lips', 'truth', 'cfg']) $('tab-' + id).hidden = id !== b.dataset.tab;
    if (b.dataset.tab === 'truth') { renderEmotions(); }
  });
  $('recForm').onsubmit = (e) => { e.preventDefault(); startRecord($('word').value); };
  $('quick').onclick = (e) => { const w = e.target.dataset?.w; if (w) { $('word').value = w; startRecord(w); } };
  $('vocab').onclick = (e) => {
    const b = e.target.closest('button'); if (!b) return;
    const w = b.dataset.w;
    if (b.dataset.act === 'del') { rec.removeWord(w); persistVocab(); renderVocab(); }
    else { $('word').value = w; startRecord(w); }
  };
  $('btnEval').onclick = () => {
    const r = rec.evaluate();
    const o = $('evalOut'); o.hidden = false;
    if (!r.n) { o.textContent = 'Za provjeru treba bar 2 primjera po riječi.'; return; }
    const conf = Object.entries(r.confusion).map(([a, m]) => `${a} → ${Object.keys(m).join(', ')}`).join('; ');
    o.innerHTML = `Unakrsna provjera (leave-one-out): <b>${Math.round(r.acc * 100)}%</b> tačno (${r.ok}/${r.n}).` + (conf ? ` Miješa: ${esc(conf)}. Snimi više primjera ili izaberi vizuelno različitije riječi.` : '');
  };
  $('btnExport').onclick = () => download('facelab-rjecnik.json', JSON.stringify(rec.toJSON()), 'application/json');
  $('importVocab').onchange = async (e) => {
    const f = e.target.files[0]; if (!f) return;
    try { rec.load(JSON.parse(await f.text())); persistVocab(); renderVocab(); toast('Rječnik uvezen.'); } catch (err) { toast('Greška pri uvozu: ' + err.message); }
    e.target.value = '';
  };
  $('btnClearVocab').onclick = () => {
    if ($('btnClearVocab').dataset.sure) { rec.templates = []; rec.dirty = true; persistVocab(); renderVocab(); $('btnClearVocab').textContent = 'Obriši rječnik'; delete $('btnClearVocab').dataset.sure; return; }
    $('btnClearVocab').dataset.sure = 1; $('btnClearVocab').textContent = 'Klikni opet za brisanje';
    setTimeout(() => { delete $('btnClearVocab').dataset.sure; $('btnClearVocab').textContent = 'Obriši rječnik'; }, 3000);
  };
  $('btnCopyTx').onclick = async () => { try { await navigator.clipboard.writeText(sessionData().transcript); toast('Tekst kopiran.'); } catch { toast('Kopiranje nije dozvoljeno.'); } };
  $('btnClearTx').onclick = () => { txWords.length = 0; renderTx(); $('visemes').innerHTML = ''; visemeSeq = []; };
  $('btnCalib').onclick = startCalib;
  $('askForm').onsubmit = (e) => { e.preventDefault(); ask(); };
  $('btnEnd').onclick = () => { truth.finish(); renderTable(); $('prompt').hidden = true; };
  $('btnNextQ').onclick = askNextFromList;
  $('btnCsv').onclick = () => download('facelab-sesija.csv', '\ufeff' + csv(), 'text/csv');
  $('btnJson').onclick = () => download('facelab-sesija.json', JSON.stringify(sessionData(), null, 2), 'application/json');
  $('btnNewSession').onclick = () => { truth.resetSession(); nextQ = 0; renderTable(); drawTimeline(); $('events').innerHTML = '<li class="muted">Još nema događaja.</li>'; toast('Nova sesija (kalibracija zadržana).'); };

  const bindRange = (id, out, key, fmt, apply) => {
    const el = $(id); el.value = cfg[key];
    const upd = () => { cfg[key] = +el.value; $(out).textContent = fmt(cfg[key]); apply(cfg[key]); store.set('cfg', cfg); };
    el.oninput = upd; upd();
  };
  bindRange('cPause', 'oPause', 'pause', (v) => v + ' ms', (v) => (mouth.pauseMs = v));
  bindRange('cSens', 'oSens', 'sens', (v) => v.toFixed(2) + '×', (v) => (mouth.sensitivity = v));
  bindRange('cMicro', 'oMicro', 'micro', (v) => v.toFixed(2), (v) => (truth.microThr = v));
  bindRange('cGaze', 'oGaze', 'gaze', (v) => v + '°', (v) => (truth.offThr = v));
  const bindTgl = (id, key, apply) => { const el = $(id); el.checked = cfg[key]; el.onchange = () => { cfg[key] = el.checked; store.set('cfg', cfg); apply?.(el.checked); }; };
  bindTgl('cMesh', 'mesh'); bindTgl('cRoi', 'roi');
  bindTgl('cMirror', 'mirror', (on) => { if (stream) setMirror(on); });

  addEventListener('keydown', (e) => {
    const tag = e.target.tagName;
    if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT' || e.ctrlKey || e.metaKey || e.altKey) return;
    if (e.code === 'Space') { e.preventDefault(); ask(); }
    else if (e.key === 'Enter') { e.preventDefault(); $('btnEnd').click(); }
    else if (e.key === 'r' || e.key === 'R') { e.preventDefault(); startRecord($('word').value); }
    else if (e.key === 'n' || e.key === 'N') { e.preventDefault(); askNextFromList(); }
    else if (e.key === 'c' || e.key === 'C') { e.preventDefault(); startCalib(); }
  });
  addEventListener('resize', () => drawTimeline());

  renderVocab(); renderTx(); renderTable(); updateCal(); renderEmotions(); drawTimeline();
  if (truth.baseline) $('btnCalib').textContent = 'Ponovi kalibraciju';
  if (location.protocol !== 'file:') loadModel().catch((e) => { console.error(e); setStatus('err', 'Model se nije učitao: ' + e.message); });

  // za testiranje iz konzole
  window.facelab = { rec, truth, pulse, mouth, get face() { return lastFace; } };
}
