import { FaceLandmarker, FilesetResolver } from '../vendor/vision_bundle.mjs?v=4';
import { IDX, bsMap, headPose } from './face.js?v=4';
import { lipFeatures, MouthActivity, LipRecognizer, resample, classifyViseme, VISEMES, NF, NREC, REC_WEIGHTS, recFeatures } from './lips.js?v=4';
import { Pulse, sampleSkin } from './pulse.js?v=4';
import { TruthAnalyzer, CHANNELS, CH, LIVE, EMOTIONS, CALIB_PROMPTS, verdict } from './truth.js?v=4';
import { AudioAnalyzer, SpeechRec } from './audio.js?v=4';
import { LRW } from './lrw.js?v=4';
import { PACKS } from './wordpacks.js?v=4';

{
  const BASE = new URL('../', import.meta.url);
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

  const cfg = Object.assign({ pause: 380, sens: 1, micro: 0.16, gaze: 14, mesh: false, mirror: true, roi: true, mic: true, lang: 'bs-BA', asr: true, autolearn: true, lrw: false }, store.get('cfg', {}));
  // v3: engleski AI čitač je isključen po defaultu (na običnoj kameri nepouzdan); mikrofon i glas uključeni
  if ((cfg.v || 0) < 3) { cfg.v = 3; cfg.lrw = false; cfg.mic = true; cfg.asr = true; store.set('cfg', cfg); }
  const mouth = new MouthActivity({ pauseMs: cfg.pause, sensitivity: cfg.sens });
  const rec = new LipRecognizer({ weights: REC_WEIGHTS });
  rec.expectNf = NREC;
  const pulse = new Pulse();
  const truth = new TruthAnalyzer();
  const audio = new AudioAnalyzer();
  const asr = new SpeechRec();
  const lrw = new LRW();
  truth.microThr = cfg.micro; truth.offThr = cfg.gaze;

  let oldVocab = false;
  try { const v = store.get('vocab', null); if (v) rec.load(v); } catch { oldVocab = true; store.set('vocab', null); }
  const savedBase = store.get('baseline2', null);
  if (savedBase) truth.loadBaseline(savedBase);

  let rest = null;
  let curViseme = 'sil', vHist = [], visemeSeq = [];
  let recState = null;   // snimanje jednog primjera
  let train = null;      // brzi trening
  const txWords = [];    // {text, conf, src}
  const pending = [];    // iskazi usana koji čekaju glas: {t0, t1, seq, lip, lrw, done}
  const lipStats = [];   // 1/0: da li su usne pogodile riječ koju je glas potvrdio (zadnjih 30)
  let lastSegEnd = 0, lastRank = null;
  const diag = { delegate: '?', frames: 0, faceFrames: 0, segments: 0, errors: [] };
  addEventListener('error', (e) => { diag.errors.push(String(e.message).slice(0, 120)); if (diag.errors.length > 5) diag.errors.shift(); });
  addEventListener('unhandledrejection', (e) => { diag.errors.push(String(e.reason?.message || e.reason).slice(0, 120)); if (diag.errors.length > 5) diag.errors.shift(); });
  const isEn = () => cfg.lang.startsWith('en');

  // Telefon (Android/iPhone) dozvoljava samo jednom korisniku mikrofon: ili prepoznavanje govora,
  // ili analiza glasa. Zato se mikrofon dodjeljuje prema otvorenoj kartici.
  const MOBILE = /Android|iPhone|iPad|iPod/i.test(navigator.userAgent) || (navigator.maxTouchPoints > 1 && /Mac/.test(navigator.platform));
  let exclusiveMic = MOBILE || store.get('exclusiveMic', false);
  let activeTab = 'lips', micOwner = 'none', audioStream = null, micChain = Promise.resolve();
  const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

  // ------------------------------------------------------------------ model lica
  async function loadModel() {
    setStatus('busy', 'Učitavam model lica (~4 MB, lokalno)…');
    const fs = await FilesetResolver.forVisionTasks(new URL('vendor/wasm', BASE).href);
    const opts = (delegate) => ({
      baseOptions: { modelAssetPath: new URL('vendor/face_landmarker.task', BASE).href, delegate },
      runningMode: 'VIDEO', numFaces: 1,
      outputFaceBlendshapes: true, outputFacialTransformationMatrixes: true,
      minFaceDetectionConfidence: 0.5, minFacePresenceConfidence: 0.5, minTrackingConfidence: 0.5,
    });
    try { landmarker = await FaceLandmarker.createFromOptions(fs, opts('GPU')); diag.delegate = 'GPU'; }
    catch (e) { console.warn('GPU nije dostupan, koristim CPU', e); landmarker = await FaceLandmarker.createFromOptions(fs, opts('CPU')); diag.delegate = 'CPU'; }
    setStatus('ok', 'Model spreman. Pokreni kameru ili učitaj video.');
    $('btnCam').disabled = false;
    listCams();
  }

  function loadLRW() {
    if (!cfg.lrw || !isEn() || lrw.status !== 'off') return;
    lrw.load(BASE, (got, total) => { lrwProgress = total ? got / total : got / 37e6; renderSources(); }).then(renderSources);
    renderSources();
  }
  let lrwProgress = 0;

  function setStatus(kind, text) {
    const s = $('status');
    s.querySelector('i').className = kind;
    s.querySelector('span').textContent = text;
  }

  async function listCams() {
    try {
      const devs = (await navigator.mediaDevices.enumerateDevices()).filter((d) => d.kind === 'videoinput');
      const sel = $('cam'), cur = sel.value;
      sel.innerHTML = '<option value="">Prednja / zadana kamera</option>' + devs.map((d, i) => `<option value="${esc(d.deviceId)}">${esc(d.label || 'Kamera ' + (i + 1))}</option>`).join('');
      sel.value = cur;
    } catch { /* nema dozvole */ }
  }

  async function startCamera() {
    stopSource();
    const id = $('cam').value;
    const vc = { deviceId: id ? { exact: id } : undefined, facingMode: id ? undefined : 'user', width: { ideal: 1280 }, height: { ideal: 720 }, frameRate: { ideal: 30 } };
    try {
      // jedan upit za dozvolu (kamera + mikrofon); zvuk se zatim vodi odvojeno
      let s;
      try { s = await navigator.mediaDevices.getUserMedia({ video: vc, audio: cfg.mic ? MIC : false }); }
      catch (e) { if (!cfg.mic) throw e; s = await navigator.mediaDevices.getUserMedia({ video: vc, audio: false }); toast('Mikrofon nije dostupan — radim samo sa kamerom.'); }
      const at = s.getAudioTracks();
      stream = new MediaStream(s.getVideoTracks());
      if (at.length) {
        if (exclusiveMic) at.forEach((t) => t.stop()); // telefon: oslobodi odmah, applyMic odlučuje ko ga uzima
        else { audioStream = new MediaStream(at); await audio.start(audioStream); truth.useAudio = true; micOwner = 'analyzer'; }
      }
      video.srcObject = stream;
      await video.play();
      tuneCamera(stream.getVideoTracks()[0]);
      setMirror(cfg.mirror);
      begin('Kamera');
      applyMic();
      listCams();
    } catch (e) {
      setStatus('err', 'Kamera nije dostupna: ' + (e.name === 'NotAllowedError' ? 'dozvola odbijena. Dozvoli kameru u pregledniku.' : e.message));
    }
  }

  const MIC = { echoCancellation: false, noiseSuppression: true, autoGainControl: false };

  // Ko treba da drži mikrofon: 'both' (računar), 'asr' (glas → tekst), 'analyzer' (analiza glasa) ili 'none'
  function wantedOwner() {
    if (!cfg.mic || !stream) return 'none';
    const asrOk = cfg.asr && asr.supported && !asr.fatal;
    if (!exclusiveMic) return asrOk ? 'both' : 'analyzer';
    return activeTab === 'truth' || !asrOk ? 'analyzer' : 'asr';
  }
  function applyMic() { micChain = micChain.then(applyMicNow).catch((e) => console.warn('mic', e)); return micChain; }
  async function applyMicNow() {
    const want = wantedOwner();
    if (want === micOwner) return;
    const needAn = want === 'both' || want === 'analyzer', needAsr = want === 'both' || want === 'asr';
    if (!needAsr) asr.stop();
    if (!needAn) { audio.stop(); truth.useAudio = false; audioStream?.getTracks().forEach((t) => t.stop()); audioStream = null; }
    if (needAn && !audio.active) {
      if (exclusiveMic) await sleep(400); // pusti da prepoznavanje oslobodi mikrofon
      try {
        audioStream = await navigator.mediaDevices.getUserMedia({ audio: MIC });
        await audio.start(audioStream); truth.useAudio = true;
      } catch (e) { console.warn('audio', e); toast('Mikrofon nije dostupan za analizu glasa.'); }
    }
    if (needAsr) { if (exclusiveMic) await sleep(250); asr.start(cfg.lang); }
    micOwner = want;
    renderSources();
  }
  // Ako prepoznavanje ne dobija zvuk dok analiza drži mikrofon: pređi na naizmjenični režim
  asr.onConflict = () => {
    if (exclusiveMic || !stream) return;
    exclusiveMic = true; store.set('exclusiveMic', true);
    micOwner = 'reset'; applyMic();
  };

  // Puls: zaključaj ekspoziciju/balans bijele nakon što se kamera smiri (auto-ekspozicija kvari rPPG)
  function tuneCamera(track) {
    if (!track?.getCapabilities) return;
    setTimeout(async () => {
      try {
        const c = track.getCapabilities(), adv = {};
        // 'single-shot' = jednom se podesi pa ostane fiksno (sigurnije od ručnog načina)
        if (c.exposureMode?.includes('single-shot')) adv.exposureMode = 'single-shot';
        if (c.whiteBalanceMode?.includes('single-shot')) adv.whiteBalanceMode = 'single-shot';
        if (Object.keys(adv).length) await track.applyConstraints({ advanced: [adv] });
        camLocked = Object.keys(adv).join(', ') || 'nije podržano';
      } catch (e) { camLocked = 'nije uspjelo'; }
    }, 2500);
  }
  let camLocked = 'čekam';

  function startFile(file) {
    stopSource();
    video.srcObject = null;
    video.src = URL.createObjectURL(file);
    video.loop = true;
    video.play().then(() => { setMirror(false); begin('Video: ' + file.name); });
  }

  function stopSource() {
    if (stream) { stream.getTracks().forEach((t) => t.stop()); stream = null; }
    audio.stop(); asr.stop(); truth.useAudio = false;
    audioStream?.getTracks().forEach((t) => t.stop()); audioStream = null; micOwner = 'none';
    if (video.src) { URL.revokeObjectURL(video.src); video.removeAttribute('src'); }
  }

  function begin(label) {
    $('empty').hidden = true;
    const fit = () => { if (video.videoWidth) $('frame').style.aspectRatio = `${video.videoWidth} / ${video.videoHeight}`; };
    fit(); video.onresize = fit;
    mouth.reset(); pulse.reset(); rest = null; truth.resetAuto(); renderTx();
    setStatus('ok', label + ' — analiza u toku.');
    loadLRW();
    if (!running) { running = true; requestAnimationFrame(loop); }
  }

  function setMirror(on) { $('frame').classList.toggle('mirror', on); }

  // ------------------------------------------------------------------ mikrofon
  audio.onFrame = (t, a) => {
    if (truth.useAudio) truth.audioFrame(t, a);
  };

  asr.onResult = (r) => {
    if (!r.final) { $('interim').textContent = r.text; return; }
    $('interim').textContent = '';
    if (!r.text) return;
    onHeard(r);
  };
  asr.onState = () => renderSources();

  // glas je čuo tekst: zamijeni nagađanje usana, i nauči usne ako je jedna riječ
  function onHeard(r) {
    const words = r.text.toLowerCase().replace(/[.,!?;:"„“]/g, '').split(/\s+/).filter(Boolean);
    // iskazi usana iz zadnjih 7 s koje glas još nije potvrdio (i ako je pretpostavka usana već upisana)
    const cand = pending.filter((p) => !p.heard && p.t1 > r.t - 7000);
    if (recState || train) return; // tokom treninga glas samo potvrđuje
    if (cand.length) {
      // uzmi sve iskaze usana od zadnjih 7 s, prvi nosi tekst
      const first = cand[0];
      // mjerenje tačnosti usana uživo: šta su usne mislile prije nego što je glas rekao istinu
      const guess = first.lip && !first.lip.rejected && !first.lip.multi ? first.lip.words[0]?.word : null;
      if (cand.length === 1 && words.length === 1 && guess && rec.words.includes(words[0])) {
        lipStats.push(guess === words[0] ? 1 : 0);
        if (lipStats.length > 30) lipStats.shift();
      }
      if (cfg.autolearn && words.length <= 3 && cand.length === 1) {
        const label = words.join(' ');
        const n = rec.templates.filter((x) => x.word === label).length;
        if (n < 8 && first.seq.length >= 6) {
          const id = rec.add(label, first.seq);
          const t = rec.templates.find((x) => x.id === id); if (t) t.auto = true;
          trimAuto(label);
          persistVocab(); renderVocab();
          flashLearn(label);
        }
      }
      for (const p of cand) { p.done = true; p.heard = true; }
      replacePlaceholder(first, words.join(' '), r.alts?.[0]?.conf ?? 0.9);
      for (const p of cand.slice(1)) removePlaceholder(p);
    } else {
      pushText(words.join(' '), r.alts?.[0]?.conf ?? 0.9, 'audio');
    }
    renderTx();
  }

  function trimAuto(word) {
    const auto = rec.templates.filter((x) => x.word === word && x.auto);
    if (auto.length > 6) rec.remove(auto[0].id);
  }

  // ------------------------------------------------------------------ petlja
  function loop() {
    if (!running) return;
    requestAnimationFrame(loop);
    if (!landmarker || video.readyState < 2 || video.currentTime === lastVT) return;
    lastVT = video.currentTime;
    const t = performance.now();
    let res;
    try { res = landmarker.detectForVideo(video, t); } catch (e) { console.error(e); return; }
    fpsN++; diag.frames++; if (res.faceLandmarks?.length) diag.faceFrames++;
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

    const aw = Math.min(480, W), ah = Math.round((H * aw) / W);
    if (ana.width !== aw) { ana.width = aw; ana.height = ah; }
    actx.drawImage(video, 0, 0, aw, ah);
    const skin = sampleSkin(actx, lm, aw, ah);
    pulse.push(t, skin.rgb, truth.headSpeed);
    truth.hr(t, pulse.bpm, pulse.quality);

    const gray = lrw.push(t, video, lm, W, H); // poravnat isječak usta 88x88

    const f = lipFeatures(lm, bs, W, H);
    const speaking = mouth.push(t, f, recFeatures(f, gray));
    if (!speaking && t - mouth.lastActive > 800) {
      if (!rest) rest = Float32Array.from(f);
      else for (let i = 0; i < NF; i++) rest[i] += (f[i] - rest[i]) * 0.05;
    }
    const v = classifyViseme(f, rest, speaking);
    vHist.push(v); if (vHist.length > 4) vHist.shift();
    const maj = majority(vHist);
    if (maj !== curViseme) {
      curViseme = maj;
      if (maj !== 'sil') pushViseme(maj);
      else if (visemeSeq.length && visemeSeq[visemeSeq.length - 1] !== '|') pushViseme('|');
    }

    truth.frame(t, bs, pose, speaking, lm);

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
    octx.fillStyle = '#b8f5d0';
    for (const i of [IDX.irisL, IDX.irisR]) { const p = lm[i]; if (p) { octx.beginPath(); octx.arc(p.x * W, p.y * H, 3 * s, 0, 7); octx.fill(); } }
    octx.lineWidth = 3 * s; octx.strokeStyle = '#b8f5d0';
    path(lm, IDX.lipsOuter, W, H); octx.stroke();
    path(lm, IDX.lipsInner, W, H);
    octx.fillStyle = speaking ? 'rgba(184,245,208,.35)' : 'rgba(184,245,208,.08)'; octx.fill();
    octx.lineWidth = 1.5 * s; octx.stroke();
    if (cfg.roi && skin?.rois) {
      octx.setLineDash([5 * s, 5 * s]); octx.strokeStyle = 'rgba(255,107,91,.85)'; octx.lineWidth = 1.5 * s;
      const kx = W / aw, ky = H / ah;
      for (const [x, y, w, h] of skin.rois) octx.strokeRect(x * kx, y * ky, w * kx, h * ky);
      octx.setLineDash([]);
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

  const SRC = { audio: 'glas', lips: 'tvoje usne', lrw: 'AI model', vz: 'oblici usta', wait: 'čekam…' };
  function pushText(text, conf, src, ref) {
    const w = { text, conf, src, ref };
    txWords.push(w);
    if (txWords.length > 200) txWords.splice(0, 50);
    return w;
  }
  function replacePlaceholder(p, text, conf) {
    const w = txWords.find((x) => x.ref === p);
    if (w) { w.text = text; w.conf = conf; w.src = 'audio'; } else pushText(text, conf, 'audio');
  }
  function removePlaceholder(p) { const i = txWords.findIndex((x) => x.ref === p); if (i >= 0) txWords.splice(i, 1); }

  function renderTx() {
    const el = $('transcript');
    if (!txWords.length) {
      const hint = !stream ? 'Pokreni kameru.' : rec.words.length ? 'Izgovori riječ — naglas ili samo usnama.' : 'Pričaj naglas, riječ po riječ. Riječi se pišu iz glasa, a program uči tvoje usne.';
      el.innerHTML = `<span class="ph">${hint}</span>`; return;
    }
    el.innerHTML = txWords.slice(-60).map((w, i, a) => {
      if (w.src === 'br') return '<br>';
      const cls = ['w', 's-' + w.src, w.conf < 0.45 ? 'lo' : '', i === a.length - 1 ? 'new' : ''].join(' ');
      const txt = w.src === 'vz' ? `<span class="vz">[${esc(w.text)}]</span>` : esc(w.text);
      return `<span class="${cls}" title="${SRC[w.src] || ''}${w.conf != null ? ' · ' + Math.round(w.conf * 100) + '%' : ''}">${txt}</span>`;
    }).join(' ');
  }

  mouth.onSegment = async (seg) => {
    diag.segments++;
    const seq = resample(seg.frames);
    if (recState?.phase === 'listen') { saveSample(seq); return; }
    if (recState) return;
    if (seg.t0 - lastSegEnd > 2500 && txWords.length && txWords[txWords.length - 1].src !== 'br') txWords.push({ src: 'br' });
    lastSegEnd = seg.t1;

    const p = { t0: seg.t0, t1: seg.t1, seq, done: false };
    pending.push(p);
    while (pending.length > 12) pending.shift();
    const listening = asr.listening && (micOwner === 'asr' || micOwner === 'both');
    const ph = pushText('…', 0.2, 'wait', p);
    renderTx();

    // 1) lični rječnik (DTW)
    const personal = rec.templates.length ? rec.recognize(seq) : null;
    p.lip = personal;
    // 2) engleski AI model
    let ai = null;
    if (cfg.lrw && isEn() && lrw.status === 'ready') ai = await lrw.recognize(seg.t0, seg.t1);
    p.lip = personal; p.lrw = ai;
    showRank(personal, ai);

    const guess = decide(personal, ai);
    const apply = () => {
      if (p.done) return;
      p.done = true;
      if (guess) { ph.text = guess.text; ph.conf = guess.conf; ph.src = guess.src; }
      else { const vz = visemesBetween(); if (vz) { ph.text = vz; ph.src = 'vz'; ph.conf = 1; } else removePlaceholder(p); }
      renderTx();
    };
    // ako mikrofon sluša, sačekaj glas do 2.5 s (tačniji je); inače odmah
    if (listening) setTimeout(apply, 2500); else apply();
  };

  function decide(personal, ai) {
    const P = personal && !personal.rejected && personal.words[0]?.word !== '?' ? personal : null;
    const pc = P ? (P.multi ? Math.min(...P.words.map((w) => w.conf)) : P.ranked[0].conf) : 0;
    const A = ai?.words?.[0];
    const ac = A ? A.conf : 0;
    if (P && A && P.words.length === 1 && ai.top.some((x) => x.word === P.words[0].word)) return { text: P.words[0].word, conf: Math.min(0.99, pc + 0.2), src: 'lips' };
    if (P && pc >= ac * 1.2) return { text: P.words.map((w) => w.word).join(' '), conf: pc, src: 'lips' };
    if (A && ac > 0.5) return { text: ai.words.map((w) => w.word).join(' '), conf: ac, src: 'lrw' };
    if (P) return { text: P.words.map((w) => w.word).join(' '), conf: pc, src: 'lips' };
    return null;
  }

  function visemesBetween() {
    const s = visemeSeq.join(' ').split('|').map((x) => x.trim()).filter(Boolean);
    const last = s[s.length - 1];
    return last ? last.split(' ').map((v) => VISEMES[v]?.label.split('/')[0] || v).join('·') : '';
  }

  function showRank(personal, ai) {
    lastRank = { personal, ai };
    $('result').hidden = false;
    const bar = (x) => `<div class="rank"><b>${esc(x.word)}</b><span><i style="width:${Math.round(x.conf * 100)}%"></i></span><em>${Math.round(x.conf * 100)}%</em></div>`;
    let h = '';
    if (personal) h += `<h3>Tvoj rječnik</h3>` + (personal.multi ? `<p class="note">Niz: <b>${esc(personal.words.map((w) => w.word).join(' '))}</b></p>` : '') + (personal.rejected ? '<p class="note">Nije dovoljno slično naučenim riječima.</p>' : '') + personal.ranked.slice(0, 3).map(bar).join('');
    if (ai) h += `<h3>Engleski AI model</h3>` + ai.top.slice(0, 5).map(bar).join('');
    $('rank').innerHTML = h || '<p class="muted">Nema kandidata — dodaj riječi u rječnik ili uključi engleski jezik za AI model.</p>';
  }

  function flashLearn(word) {
    const n = rec.templates.filter((x) => x.word === word).length;
    $('learnNote').textContent = `Naučeno iz glasa: „${word}“ (${n} primjer${n === 1 ? '' : 'a'})`;
    $('learnNote').hidden = false;
    clearTimeout(flashLearn.t); flashLearn.t = setTimeout(() => ($('learnNote').hidden = true), 3500);
  }

  // ------------------------------------------------------------------ snimanje i brzi trening
  function startRecord(word, countdown = true) {
    word = (word || '').trim().toLowerCase();
    if (!word) { toast('Upiši riječ koju želiš snimiti.'); $('word').focus(); return; }
    if (!lastFace) { toast('Prvo pokreni kameru — lice mora biti u kadru.'); return; }
    recState = { word, phase: 'count', t: performance.now() };
    let n = countdown ? 3 : 0;
    const tick = () => {
      if (!recState) return;
      if (n > 0) { banner(`<span class="count">${n}</span><small>pripremi se da izgovoriš: <b>${esc(word)}</b></small>`); n--; setTimeout(tick, 700); }
      else {
        recState.phase = 'listen'; recState.t = performance.now();
        mouth.reset();
        banner(`${esc(word)}<small>${train ? `trening ${train.i + 1}/${train.list.length} · ` : ''}izgovori sada…</small>`);
        recState.timer = setTimeout(() => {
          if (recState?.phase !== 'listen') return;
          recState = null; banner(null);
          if (train) { train.miss++; nextTrain(); } else toast('Nije detektovan pokret usana. Pokušaj ponovo, malo jasnije.');
        }, 5000);
      }
    };
    tick();
  }

  function saveSample(seq) {
    clearTimeout(recState.timer);
    const w = recState.word;
    recState = null;
    banner(null);
    if (seq.length < 6) { if (train) nextTrain(); else toast('Prekratko — pokušaj ponovo.'); return; }
    rec.add(w, seq);
    persistVocab();
    renderVocab();
    if (train) { train.ok++; setTimeout(nextTrain, 450); return; }
    const n = rec.templates.filter((t) => t.word === w).length;
    toast(`Snimljeno: „${w}“ (${n}. primjer)${n < 3 ? ' — snimi još ' + (3 - n) : ''}`);
  }

  function startTraining() {
    if (!lastFace) { toast('Prvo pokreni kameru — lice mora biti u kadru.'); return; }
    const pack = PACKS[$('pack').value];
    const reps = +$('packReps').value;
    const list = [];
    for (let r = 0; r < reps; r++) list.push(...pack.words);
    train = { list, i: -1, ok: 0, miss: 0 };
    $('btnTrain').textContent = 'Prekini trening';
    nextTrain();
  }
  function nextTrain() {
    if (!train) return;
    train.i++;
    if (train.i >= train.list.length) {
      const r = train; stopTraining();
      toast(`Trening gotov: ${r.ok} primjera snimljeno${r.miss ? `, ${r.miss} preskočeno` : ''}.`);
      return;
    }
    $('trainProg').hidden = false;
    $('trainProg').firstElementChild.style.width = ((train.i / train.list.length) * 100) + '%';
    startRecord(train.list[train.i], false);
  }
  function stopTraining() {
    train = null; if (recState) { clearTimeout(recState.timer); recState = null; } banner(null);
    $('btnTrain').textContent = 'Počni trening'; $('trainProg').hidden = true;
  }

  function persistVocab() { store.set('vocab', rec.toJSON()); }

  function renderVocab() {
    renderSources();
    const words = rec.words;
    const el = $('vocab');
    $('vocabCount').textContent = words.length ? `${words.length} riječi · ${rec.templates.length} primjera` : '';
    if (!words.length) { el.innerHTML = '<li class="empty-v">Rječnik je prazan. Pokreni brzi trening ili samo pričaj naglas sa uključenim mikrofonom — program sam uči tvoje usne.</li>'; return; }
    el.innerHTML = words.map((w) => {
      const n = rec.templates.filter((t) => t.word === w).length;
      const dots = Array.from({ length: Math.min(8, Math.max(5, n)) }, (_, i) => `<i class="${i < n ? 'f' : ''}"></i>`).join('');
      return `<li><b>${esc(w)}</b><span class="dots" title="${n} primjera">${dots}</span><button data-act="more" data-w="${esc(w)}">+ primjer</button><button data-act="del" data-w="${esc(w)}" aria-label="Obriši ${esc(w)}">Obriši</button></li>`;
    }).join('');
  }

  function renderSources() {
    const dot = (k) => `<i class="d ${k}"></i>`;
    const lr = !cfg.lrw ? [dot(''), 'isključen'] : !isEn() ? [dot(''), 'radi kad je jezik engleski'] : lrw.status === 'ready' ? [dot('ok'), 'spreman · 500 riječi'] : lrw.status === 'loading' ? [dot('busy'), `učitavam ${Math.round(lrwProgress * 100)}%`] : lrw.status === 'error' ? [dot('err'), esc(lrw.error || 'greška')] : [dot(''), 'učitava se po pokretanju kamere'];
    const ERR = { network: 'nema interneta (glas obrađuje Google/Apple)', 'audio-capture': 'mikrofon zauzet', 'language-not-supported': 'jezik nije podržan u ovom pregledniku', 'not-allowed': 'dozvola za mikrofon odbijena', 'service-not-allowed': 'preglednik ne dozvoljava prepoznavanje (probaj Chrome)' };
    const sr = !asr.supported ? [dot('err'), 'ovaj preglednik ne podržava — koristi Chrome (Android/računar) ili Safari (iPhone)'] : !cfg.asr ? [dot(''), 'isključeno u postavkama'] : !cfg.mic ? [dot(''), 'mikrofon isključen'] : !stream ? [dot(''), 'pokreni kameru'] : exclusiveMic && activeTab === 'truth' ? [dot(''), 'pauzirano dok je otvoren detektor (mikrofon mjeri glas)'] : asr.fatal || asr.error ? [dot('err'), esc(ERR[asr.error] || asr.error)] : asr.running ? [dot('ok'), `sluša · ${esc(asr.usedLang || cfg.lang)}${asr.heard ? ` · ${asr.heard} fraza` : ''}`] : [dot('busy'), 'pokrećem…'];
    const acc = lipStats.length >= 3 ? ` · pogađa ${lipStats.reduce((a, b) => a + b, 0)}/${lipStats.length} (provjereno glasom)` : '';
    const lp = rec.words.length ? [dot('ok'), `${rec.words.length} riječi${acc}`] : [dot(''), 'prazan — uči dok pričaš naglas'];
    $('sources').innerHTML = `<li>${lr[0]}<b>Engleski AI čitač usana</b><span>${lr[1]}</span></li><li>${sr[0]}<b>Glas → tekst (sve riječi)</b><span>${sr[1]}</span></li><li>${lp[0]}<b>Tvoje usne (lični rječnik)</b><span>${lp[1]}</span></li>`;
  }

  // ------------------------------------------------------------------ UI osvježavanje
  function diagText() {
    const tr = stream?.getVideoTracks()[0], st = tr?.getSettings?.() || {};
    const yn = (b) => (b ? 'da' : 'ne');
    return [
      `FaceLab dijagnostika · ${new Date().toISOString()}`,
      `Uređaj: ${MOBILE ? 'telefon/tablet' : 'računar'} · ${navigator.userAgent}`,
      `Ekran: ${innerWidth}x${innerHeight} @${devicePixelRatio} · HTTPS: ${yn(isSecureContext)}`,
      `Model lica: ${landmarker ? 'učitan (' + diag.delegate + ')' : 'nije učitan'}`,
      `Kamera: ${stream ? `${st.width}x${st.height} @${Math.round(st.frameRate || 0)} fps (obrada ${fps.toFixed(0)} fps)` : 'nije pokrenuta'} · ekspozicija: ${camLocked}`,
      `Lice pronađeno: ${diag.frames ? Math.round((diag.faceFrames / diag.frames) * 100) : 0}% frejmova (${diag.frames})`,
      `Mikrofon: ${cfg.mic ? 'uključen' : 'isključen'} · vlasnik: ${micOwner} · režim: ${exclusiveMic ? 'naizmjenično (telefon)' : 'istovremeno'} · analiza: ${audio.active ? Math.round(audio.db) + ' dB, pod ' + Math.round(audio.floor) + ' dB' : 'ne'}`,
      `Glas→tekst: podržano ${yn(asr.supported)} · uključeno ${yn(cfg.asr)} · radi ${yn(asr.running)} · jezik ${asr.usedLang || cfg.lang} · zvuk stiže ${yn(asr.audioOk)} · fraza ${asr.heard} · greška ${asr.error || '—'} · neuspjeha ${asr.fails}`,
      `Usne: segmenata ${diag.segments} · rječnik ${rec.words.length} riječi / ${rec.templates.length} primjera · prag pokreta ${mouth.threshold.toFixed(2)} (pod ${mouth.floor.toFixed(2)})`,
      `Engleski AI: ${lrw.status}${lrw.error ? ' (' + lrw.error + ')' : ''}`,
      `Puls: ${pulse.bpm ? Math.round(pulse.bpm) : '—'} bpm · kvalitet ${Math.round(pulse.quality * 100)}%`,
      `Stres baza: ${truth.baseKind || 'skuplja se ' + Math.round(truth.autoProgress * 100) + '%'} · indeks ${Math.round(truth.live.score)}`,
      `Greške: ${diag.errors.join(' | ') || '—'}`,
    ].join('\n');
  }

  function setChip(id, text, cls = '') { const e = $(id); e.textContent = text; e.className = 'chip ' + cls; }
  function pct(e, v) { $(e).style.width = Math.max(0, Math.min(100, v * 100)) + '%'; }

  let lastTimeline = 0;
  function ui(t) {
    const F = lastFace;
    setChip('hudFps', fps.toFixed(0) + ' fps');
    if (!F) return;
    setChip('hudFace', 'Lice praćeno', 'on');
    const sp = truth.isSpeaking;
    setChip('hudSpeak', sp ? 'Govori' : 'Tišina', sp ? 'on' : '');
    if (audio.active) setChip('hudMic', `Mikrofon ${Math.round(audio.db)} dB${audio.f0 ? ' · ' + Math.round(audio.f0) + ' Hz' : ''}`, audio.speaking ? 'on' : '');
    else if (micOwner === 'asr') setChip('hudMic', asr.running ? 'Mikrofon → tekst' : 'Mikrofon…', asr.running ? 'on' : '');
    else setChip('hudMic', 'Mikrofon isključen');
    const vv = VISEMES[curViseme];
    $('vBig').textContent = vv.label;
    $('vName').textContent = vv.name;
    const f = F.f;
    pct('barOpen', f[0] / 0.35); pct('barWide', (f[2] - 0.6) / 0.5);
    pct('barRound', Math.max(f[12], f[13])); pct('barMotion', mouth.energy / (mouth.threshold * 2.5));
    $('mouthInfo').textContent = `Otvor usta ${(f[0] * 100).toFixed(0)} · pokret ${mouth.energy.toFixed(2)} (prag ${mouth.threshold.toFixed(2)})`;

    const L = truth.live;
    const v = verdict(L.score, !!truth.base);
    const kind = truth.baseKind;
    $('gNum').textContent = kind ? Math.round(L.score) : '…';
    $('gauge').dataset.level = kind ? v.level : 0;
    $('gVerdict').textContent = kind ? ['Mirno', 'Pojačana reakcija', 'Jaka reakcija'][v.level] : `Upoznajem tvoje lice… ${Math.round(truth.autoProgress * 100)}%`;
    if (t - (ui.calT || 0) > 1000) { ui.calT = t; updateCal(); }
    renderMetrics(L);
    renderPulse();
    renderEmotions();
    drawSpark();
    if (truth.calib) { $('calProg').hidden = false; $('calProg').firstElementChild.style.width = Math.min(100, truth.calib.progress * 100) + '%'; }
    const q = truth.cur;
    $('qState').textContent = q ? (q.type === 'C' ? 'Kalibracija: ' : `Aktivno (${TYPE[q.type]}): `) + `„${q.text}“ — ` + (q.latency != null ? `odgovor počeo nakon ${q.latency.toFixed(2)} s` : `čekam odgovor… ${((t - q.tAsk) / 1000).toFixed(1)} s`) : 'Nema aktivnog pitanja.';
    if (t - lastTimeline > 500) { lastTimeline = t; drawTimeline(); }
  }

  function renderMetrics(L) {
    $('metrics').innerHTML = LIVE.map((k) => {
      const m = CH[k];
      const v = L.metrics[k], z = L.z[k];
      const has = v != null && Number.isFinite(v);
      const pos = (zz) => Math.max(0, Math.min(100, ((zz + 1) / 4) * 100));
      let bar = '';
      if (has && z != null) { const a = pos(0), c = pos(z); bar = `<i class="${z > 2 ? 'hi' : z < 0 ? 'neg' : ''}" style="left:${Math.min(a, c)}%;width:${Math.max(1.5, Math.abs(c - a))}%"></i>`; }
      const b = truth.base?.[k];
      const title = b ? `baza ${m.fmt(b.mean)} ± ${b.sd.toFixed(2)}` : 'bez kalibracije';
      const label = k === 'hr' ? 'Puls vs. baza' : k === 'f0' ? 'Glas vs. baza' : m.label;
      return `<div class="m" title="${title}"><span>${label}</span><b>${has ? m.fmt(v) : '—'}<small>${m.unit}</small></b><div class="zbar">${bar}</div></div>`;
    }).join('');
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
    const q = truth.cur && truth.cur.type !== 'C' ? ` · P${truth.cur.num}` : '';
    li.innerHTML = `<b>${esc(EMO_LABEL[ev.ch])}</b><span>${Math.round(ev.dur)} ms · jačina ${(ev.peak * 100).toFixed(0)}${q}</span><time>${clock()}</time>`;
    el.prepend(li);
    while (el.children.length > 30) el.lastChild.remove();
  };

  function clock() { return new Date().toLocaleTimeString('bs', { hour: '2-digit', minute: '2-digit', second: '2-digit' }); }

  function drawSpark() {
    const c = $('spark'), w = c.clientWidth, h = c.height, x = c.getContext('2d');
    if (c.width !== w) c.width = w;
    x.clearRect(0, 0, w, h);
    const s = truth.series.slice(-240);
    if (s.length < 2) return;
    x.strokeStyle = getComputedStyle($('gauge')).color; x.lineWidth = 2;
    x.beginPath();
    s.forEach((p, i) => { const X = (i / 239) * w, Y = h - 2 - (p.score / 100) * (h - 4); i ? x.lineTo(X, Y) : x.moveTo(X, Y); });
    x.stroke();
  }

  const TYPE = { R: 'relevantno', K: 'kontrolno', N: 'neutralno', C: 'kalibracija' };
  const TYPE_COL = { R: '#ff6b5b', K: '#2fd17a', N: '#9a9a9a' };
  function drawTimeline() {
    const c = $('timeline'), w = c.clientWidth, h = 150, x = c.getContext('2d');
    const dpr = devicePixelRatio || 1;
    if (c.width !== Math.round(w * dpr)) { c.width = Math.round(w * dpr); c.height = h * dpr; }
    x.setTransform(dpr, 0, 0, dpr, 0, 0);
    x.clearRect(0, 0, w, h);
    const s = truth.series;
    const ink = getComputedStyle(document.body).color;
    x.font = '12px Inter, sans-serif'; x.fillStyle = ink; x.globalAlpha = 0.55;
    if (s.length < 2) { x.fillText('Vremenska linija pojaviće se kad analiza počne.', 12, 24); x.globalAlpha = 1; return; }
    const t0 = s[0].t, t1 = s[s.length - 1].t, span = Math.max(10000, t1 - t0);
    const X = (t) => 36 + ((t - t0) / span) * (w - 46), Y = (v) => h - 22 - (v / 100) * (h - 40);
    for (const v of [35, 60, 100]) { x.globalAlpha = 0.25; x.fillRect(36, Y(v), w - 46, 1); x.globalAlpha = 0.6; x.fillText(String(v), 6, Y(v) + 4); }
    for (const q of truth.questions) {
      const a = X(Math.max(q.tAsk, t0)), b = X(q.tEnd ?? t1);
      if (b < 36) continue;
      x.globalAlpha = q.type === 'C' ? 0.08 : 0.18; x.fillStyle = q.type === 'C' ? ink : TYPE_COL[q.type];
      x.fillRect(a, 8, Math.max(2, b - a), h - 30);
      x.globalAlpha = 0.85; x.fillStyle = ink;
      if (q.type !== 'C') x.fillText(q.type + q.num, a + 3, 20);
    }
    x.fillStyle = '#ff6b5b'; x.globalAlpha = 0.9;
    for (const e of truth.events) if (e.kind === 'micro' && e.t >= t0) x.fillRect(X(e.t) - 1, h - 20, 2, 8);
    x.globalAlpha = 1; x.strokeStyle = ink; x.lineWidth = 2; x.beginPath();
    s.forEach((p, i) => { i ? x.lineTo(X(p.t), Y(p.score)) : x.moveTo(X(p.t), Y(p.score)); });
    x.stroke();
    x.fillStyle = ink; x.globalAlpha = 0.6;
    x.fillText(`${Math.round(span / 1000)} s`, w - 40, h - 4);
    x.globalAlpha = 1;
  }

  // ------------------------------------------------------------------ pitanja
  const qType = () => document.querySelector('input[name=qtype]:checked')?.value || 'R';
  function ask(text, type) {
    if (!lastFace) { toast('Pokreni kameru — lice mora biti u kadru.'); return; }
    if (truth.calib) { toast('Sačekaj kraj kalibracije.'); return; }
    const q = truth.ask(text || $('qText').value.trim(), type || qType());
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
    store.set('baseline2', b);
    $('calProg').hidden = true;
    $('btnCalib').textContent = 'Ponovi kalibraciju';
    $('prompt').hidden = true;
    updateCal();
    toast('Kalibracija gotova. Postavljaj pitanja — miješaj kontrolna (K) i relevantna (R).');
  };

  function updateCal() {
    const b = truth.baseline;
    const parts = [];
    if (b?.hrabs) parts.push(`puls ${Math.round(b.hrabs.mean)} bpm`);
    if (b?.f0abs) parts.push(`glas ${Math.round(b.f0abs.mean)} Hz`);
    if (b?.latency) parts.push(`latencija ${b.latency.mean.toFixed(2)} s`);
    const A = truth.autoBase;
    $('gCal').textContent = b ? `Kalibrisano ${new Date(b.t).toLocaleString('bs')}${parts.length ? ' · ' + parts.join(' · ') : ''}`
      : A ? `Automatska lična baza (zadnje 3 min)${A.hrabs ? ` · puls ${Math.round(A.hrabs.mean)} bpm` : ''}. Za ispitivanje je tačnija kalibracija.`
      : 'Sjedi mirno ~20 s da program upozna tvoje normalno stanje (ili uradi kalibraciju).';
  }

  function startCalib() {
    if (!lastFace) { toast('Pokreni kameru — lice mora biti u kadru.'); return; }
    if (truth.calib) { truth.cancelCalibration(); $('calProg').hidden = true; $('btnCalib').innerHTML = 'Kalibracija 50 s <kbd>C</kbd>'; $('prompt').hidden = true; return; }
    truth.startCalibration(CALIB_PROMPTS, 50000);
    $('btnCalib').textContent = 'Prekini kalibraciju';
    toast('Kalibracija: sjedi mirno i iskreno odgovaraj naglas na pitanja na ekranu.');
  }

  let nextQ = 0;
  function parseList() {
    return $('qList').value.split('\n').map((s) => s.trim()).filter(Boolean).map((s) => {
      const m = s.match(/^([RKN])\s*[:.)-]\s*(.+)$/i);
      return m ? { type: m[1].toUpperCase(), text: m[2] } : { type: 'R', text: s };
    });
  }
  function askNextFromList() {
    const list = parseList();
    if (!list.length) { toast('Lista pitanja je prazna.'); return; }
    const q = list[nextQ++ % list.length];
    ask(q.text, q.type);
  }

  function cell(q, k) {
    const v = q.metrics?.[k]; const c = CH[k];
    if (v == null || !Number.isFinite(v)) return '—';
    const z = q.z?.[k];
    return `${c.fmt(v)}${c.unit === '%' ? '%' : ''}${z != null ? ` <span class="muted small">(${z >= 0 ? '+' : ''}${z.toFixed(1)}σ)</span>` : ''}`;
  }

  function renderTable() {
    const qs = truth.questions.filter((q) => q.type !== 'C');
    const tb = $('qtable').tBodies[0];
    if (!qs.length) { tb.innerHTML = '<tr class="emptyrow"><td colspan="11">Postavi pitanje (Space). Za pouzdanu ocjenu postavi bar 2 kontrolna (K) i relevantna (R) pitanja.</td></tr>'; return; }
    tb.innerHTML = qs.map((q) => {
      const tag = `<span class="qt q${q.type}">${q.type}</span>`;
      if (q.score == null) return `<tr><td>${q.num}</td><td>${tag}</td><td class="q">${esc(q.text)}</td><td colspan="8" class="muted">u toku…</td></tr>`;
      const micro = (q.events || []).filter((e) => e.kind === 'micro');
      const ess = q.ess ? `<b>${q.ess.total > 0 ? '+' : ''}${q.ess.total}</b> <span class="muted small">vs ${q.ess.n} K</span>` : '—';
      return `<tr><td>${q.num}</td><td>${tag}</td><td class="q">${esc(q.text)}</td><td>${q.latency != null ? cell(q, 'latency') : 'bez odgovora'}</td><td>${cell(q, 'hr')}${q.final ? '' : ' <span class="muted small">…</span>'}</td><td>${cell(q, 'f0')}</td><td>${cell(q, 'act')}</td><td>${micro.length}${micro.length ? ` <span class="muted small">${esc([...new Set(micro.map((e) => EMO_LABEL[e.ch]))].join(', '))}</span>` : ''}</td><td><b>${Math.round(q.score)}</b></td><td>${ess}</td><td><span class="pill l${q.verdict.level}">${esc(q.verdict.text)}</span></td></tr>`;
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
    const b = truth.baseline ? Object.fromEntries(Object.entries(truth.baseline).filter(([k]) => k !== 'neutral')) : null;
    return {
      created: new Date().toISOString(), baseline: b,
      questions: truth.questions.filter((q) => q.type !== 'C').map((q) => ({ id: q.num, type: q.type, text: q.text, latency: q.latency, reaction: q.score, comparison: q.ess?.total ?? null, verdict: q.verdict?.text, metrics: q.metrics, z: q.z, microexpressions: (q.events || []).filter((e) => e.kind === 'micro').map((e) => ({ emotion: EMO_LABEL[e.ch], ms: Math.round(e.dur) })) })),
      transcript: txWords.filter((w) => w.src !== 'br').map((w) => w.text).join(' '),
    };
  }
  function csv() {
    const keys = CHANNELS.map((c) => c.key);
    const head = ['id', 'tip', 'pitanje', ...keys, 'reakcija', 'poredjenje_K_R', 'ocjena'];
    const r = sessionData().questions.map((q) => [q.id, q.type, q.text, ...keys.map((k) => q.metrics?.[k] != null && Number.isFinite(q.metrics[k]) ? (+q.metrics[k]).toFixed(3) : ''), q.reaction?.toFixed(0), q.comparison ?? '', q.verdict]);
    return [head, ...r].map((row) => row.map((v) => `"${String(v ?? '').replace(/"/g, '""')}"`).join(',')).join('\n');
  }

  let toastT = 0;
  function toast(msg) { const t = $('toast'); t.textContent = msg; t.hidden = false; clearTimeout(toastT); toastT = setTimeout(() => (t.hidden = true), 3600); }
  function banner(html) { const b = $('banner'); if (!html) { b.hidden = true; return; } b.innerHTML = `<div>${html}</div>`; b.hidden = false; }

  // ------------------------------------------------------------------ događaji
  $('btnCam').onclick = startCamera;
  $('cam').onchange = () => { if (stream) startCamera(); };
  $('file').onchange = (e) => { const f = e.target.files[0]; if (f) startFile(f); e.target.value = ''; };
  document.querySelectorAll('.tabs button').forEach((b) => b.onclick = () => {
    document.querySelectorAll('.tabs button').forEach((x) => x.setAttribute('aria-selected', x === b));
    for (const id of ['lips', 'truth', 'cfg']) $('tab-' + id).hidden = id !== b.dataset.tab;
    activeTab = b.dataset.tab; applyMic(); renderSources();
    if (b.dataset.tab === 'truth') renderEmotions();
  });
  $('recForm').onsubmit = (e) => { e.preventDefault(); startRecord($('word').value); };
  $('quick').onclick = (e) => { const w = e.target.dataset?.w; if (w) { $('word').value = w; startRecord(w); } };
  $('vocab').onclick = (e) => {
    const b = e.target.closest('button'); if (!b) return;
    const w = b.dataset.w;
    if (b.dataset.act === 'del') { rec.removeWord(w); persistVocab(); renderVocab(); renderSources(); }
    else { $('word').value = w; startRecord(w); }
  };
  $('pack').innerHTML = Object.entries(PACKS).map(([k, p]) => `<option value="${k}">${esc(p.label)} (${p.words.length})</option>`).join('');
  $('btnTrain').onclick = () => (train ? stopTraining() : startTraining());
  $('btnEval').onclick = () => {
    const r = rec.evaluate();
    const o = $('evalOut'); o.hidden = false;
    if (!r.n) { o.textContent = 'Za provjeru treba bar 2 primjera po riječi.'; return; }
    const conf = Object.entries(r.confusion).map(([a, m]) => `${a} → ${Object.keys(m).join(', ')}`).join('; ');
    o.innerHTML = `Unakrsna provjera: <b>${Math.round(r.acc * 100)}%</b> tačno (${r.ok}/${r.n}).` + (conf ? ` Miješa: ${esc(conf)}. Snimi više primjera ovih riječi.` : '');
  };
  $('btnExport').onclick = () => download('facelab-rjecnik.json', JSON.stringify(rec.toJSON()), 'application/json');
  $('importVocab').onchange = async (e) => {
    const f = e.target.files[0]; if (!f) return;
    try { rec.load(JSON.parse(await f.text())); persistVocab(); renderVocab(); renderSources(); toast('Rječnik uvezen.'); } catch (err) { toast('Greška pri uvozu: ' + err.message); }
    e.target.value = '';
  };
  $('btnClearVocab').onclick = () => {
    const b = $('btnClearVocab');
    if (b.dataset.sure) { rec.templates = []; rec.dirty = true; persistVocab(); renderVocab(); renderSources(); b.textContent = 'Obriši rječnik'; delete b.dataset.sure; return; }
    b.dataset.sure = 1; b.textContent = 'Klikni opet za brisanje';
    setTimeout(() => { delete b.dataset.sure; b.textContent = 'Obriši rječnik'; }, 3000);
  };
  $('btnCopyTx').onclick = async () => { try { await navigator.clipboard.writeText(sessionData().transcript); toast('Tekst kopiran.'); } catch { toast('Kopiranje nije dozvoljeno.'); } };
  $('btnClearTx').onclick = () => { txWords.length = 0; pending.length = 0; renderTx(); $('visemes').innerHTML = ''; visemeSeq = []; };
  $('btnCalib').onclick = startCalib;
  $('askForm').onsubmit = (e) => { e.preventDefault(); ask(); };
  $('btnEnd').onclick = () => { truth.finish(); renderTable(); $('prompt').hidden = true; };
  $('btnNextQ').onclick = askNextFromList;
  $('btnDiag').onclick = async () => { const txt = diagText(); $('diag').textContent = txt; try { await navigator.clipboard.writeText(txt); toast('Izvještaj kopiran — zalijepi ga u poruku.'); } catch { toast('Označi tekst izvještaja i kopiraj ručno.'); } };
  const micModeLabel = () => ($('btnMicMode').textContent = 'Mikrofon: ' + (exclusiveMic ? 'naizmjenično (glas→tekst ili analiza glasa)' : 'oboje istovremeno'));
  micModeLabel();
  setInterval(() => { if (activeTab === 'cfg') $('diag').textContent = diagText(); }, 1000);
  $('btnMicMode').onclick = () => { exclusiveMic = !exclusiveMic; store.set('exclusiveMic', exclusiveMic); micModeLabel(); if (stream) startCamera(); };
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
  const bindTgl = (id, key, apply) => { const el = $(id); el.checked = cfg[key]; el.onchange = () => { cfg[key] = el.checked; store.set('cfg', cfg); apply?.(el.checked); renderSources(); }; };
  bindTgl('cMesh', 'mesh'); bindTgl('cRoi', 'roi');
  bindTgl('cMirror', 'mirror', (on) => { if (stream) setMirror(on); });
  bindTgl('cMic', 'mic', () => { if (stream) startCamera(); });
  bindTgl('cAsr', 'asr', () => applyMic());
  bindTgl('cLearn', 'autolearn');
  bindTgl('cLrw', 'lrw', (on) => { if (on && running) loadLRW(); });
  $('lang').value = cfg.lang;
  $('lang').onchange = () => { cfg.lang = $('lang').value; store.set('cfg', cfg); asr.error = null; if (asr.listening) asr.start(cfg.lang); if (running) loadLRW(); renderSources(); };

  addEventListener('keydown', (e) => {
    const tag = e.target.tagName;
    if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT' || e.ctrlKey || e.metaKey || e.altKey) return;
    if (e.code === 'Space') { e.preventDefault(); ask(); }
    else if (e.key === 'Enter') { e.preventDefault(); $('btnEnd').click(); }
    else if (e.key === 'r' || e.key === 'R') { e.preventDefault(); startRecord($('word').value); }
    else if (e.key === 'n' || e.key === 'N') { e.preventDefault(); askNextFromList(); }
    else if (e.key === 'c' || e.key === 'C') { e.preventDefault(); startCalib(); }
    else if (e.key === 'k' || e.key === 'K') { e.preventDefault(); $('qtK').checked = true; }
    else if (e.key === 'l' || e.key === 'L') { e.preventDefault(); $('qtR').checked = true; }
  });
  addEventListener('resize', () => drawTimeline());

  renderVocab(); renderTx(); renderTable(); updateCal(); renderEmotions(); drawTimeline(); renderSources();
  if (oldVocab) setTimeout(() => toast('Čitanje s usana je poboljšano (novi format) — stari rječnik treba ponovo snimiti.'), 800);
  if (truth.baseline) $('btnCalib').textContent = 'Ponovi kalibraciju';
  if (location.protocol !== 'file:') loadModel().catch((e) => { console.error(e); setStatus('err', 'Model se nije učitao: ' + e.message); });

  window.facelab = { get micOwner() { return micOwner; }, set micOwner(v) { micOwner = v; }, lipStats, rec, truth, pulse, mouth, audio, asr, lrw, txWords, get face() { return lastFace; } };
}
