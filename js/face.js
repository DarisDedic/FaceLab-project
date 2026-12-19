// Zajedničke konstante i pomoćne funkcije za MediaPipe Face Landmarker (478 tačaka + 52 blendshape signala)

export const IDX = {
  lipsOuter: [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 375, 321, 405, 314, 17, 84, 181, 91, 146],
  lipsInner: [78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308, 324, 318, 402, 317, 14, 87, 178, 88, 95],
  eyeR: [33, 246, 161, 160, 159, 158, 157, 173, 133, 155, 154, 153, 145, 144, 163, 7],
  eyeL: [263, 466, 388, 387, 386, 385, 384, 398, 362, 382, 381, 380, 374, 373, 390, 249],
  browR: [70, 63, 105, 66, 107],
  browL: [300, 293, 334, 296, 336],
  oval: [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152,
    148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109],
  irisR: 468, irisL: 473,
};

// Blendshape rezultati -> obični objekt {ime: vrijednost}
export function bsMap(categories) {
  const o = {};
  if (categories) for (const c of categories) o[c.categoryName] = c.score;
  return o;
}

export const avg2 = (bs, a) => ((bs[a + 'Left'] || 0) + (bs[a + 'Right'] || 0)) / 2;
export const diff2 = (bs, a) => Math.abs((bs[a + 'Left'] || 0) - (bs[a + 'Right'] || 0));

// Udaljenost u 3D (piksel-ekvivalent), z je u istoj skali kao x
export function d3(a, b, W, H) {
  const dx = (a.x - b.x) * W, dy = (a.y - b.y) * H, dz = (a.z - b.z) * W;
  return Math.sqrt(dx * dx + dy * dy + dz * dz);
}

// Poza glave iz 4x4 matrice transformacije (column-major), u stepenima
export function headPose(m) {
  if (!m) return null;
  const d = m.data || m;
  const r2d = 180 / Math.PI;
  const yaw = Math.atan2(d[8], d[10]) * r2d;
  const pitch = Math.atan2(-d[9], Math.hypot(d[8], d[10])) * r2d;
  const roll = Math.atan2(d[1], d[5]) * r2d;
  return { yaw, pitch, roll, tx: d[12], ty: d[13], tz: d[14] };
}

// Smjer pogleda iz blendshape signala (-1..1)
export function gazeFromBs(bs) {
  const left = ((bs.eyeLookOutLeft || 0) + (bs.eyeLookInRight || 0)) / 2;
  const right = ((bs.eyeLookInLeft || 0) + (bs.eyeLookOutRight || 0)) / 2;
  const up = avg2(bs, 'eyeLookUp');
  const down = avg2(bs, 'eyeLookDown');
  return { h: left - right, v: up - down };
}

export function polyArea2D(lm, idx, W, H) {
  let a = 0;
  for (let i = 0; i < idx.length; i++) {
    const p = lm[idx[i]], q = lm[idx[(i + 1) % idx.length]];
    a += p.x * W * q.y * H - q.x * W * p.y * H;
  }
  return Math.abs(a) / 2;
}

export const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
export const lerp = (a, b, t) => a + (b - a) * t;
