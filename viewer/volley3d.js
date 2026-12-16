/* volley3d in de browser: dezelfde pipeline als het Python-pakket (volley3d/), maar volledig lokaal.
 *
 *   video ──► frames (seek + canvas) ──► YOLO11-pose (ONNX Runtime Web) + bal (kleur) ──► Camera (net)
 *         ──► reconstruct() ──► smash3d.json-object, hetzelfde formaat als de Python-pipeline
 *
 * De video verlaat het toestel niet. Camera, cleanKeypoints en reconstruct volgen camera.py en reconstruct.py
 * regel voor regel; tests/parity.mjs vergelijkt ze met de Python-uitvoer.
 * Licentie: AGPL-3.0-only (zie LICENSE), net als de YOLO-gewichten van Ultralytics.
 */
(function (root) {
'use strict';

// ---------------------------------------------------------------- numeriek (numpy/scipy-equivalenten)
const pyRound = x => { const f = Math.floor(x), d = x - f; return d > 0.5 ? f + 1 : d < 0.5 ? f : (f % 2 === 0 ? f : f + 1); };
const r3 = x => Math.round(x * 1000) / 1000, r2 = x => Math.round(x * 100) / 100;
const range = (a, b) => Array.from({ length: Math.max(0, b - a) }, (_, i) => a + i);
const median = a => { const s = a.filter(v => !Number.isNaN(v)).sort((x, y) => x - y), n = s.length; return n ? (n % 2 ? s[(n - 1) / 2] : (s[n / 2 - 1] + s[n / 2]) / 2) : NaN; };
const argmin = a => { let k = 0; for (let i = 1; i < a.length; i++) if (a[i] < a[k] || (Number.isNaN(a[k]) && !Number.isNaN(a[i]))) k = i; return k; };
const argmax = a => argmin(a.map(v => -v));
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const norm = a => Math.hypot(...a);
const sub = (a, b) => a.map((v, i) => v - b[i]);
const scale = (a, s) => a.map(v => v * s);

/** np.interp(idx, idx[ok], s[ok]) met constante extrapolatie. */
function interpNaN(s) {
  const ok = []; s.forEach((v, i) => { if (!Number.isNaN(v)) ok.push(i); });
  if (ok.length === 0) return s.slice();
  const out = new Array(s.length);
  let k = 0;
  for (let i = 0; i < s.length; i++) {
    if (i <= ok[0]) { out[i] = s[ok[0]]; continue; }
    if (i >= ok[ok.length - 1]) { out[i] = s[ok[ok.length - 1]]; continue; }
    while (ok[k + 1] < i) k++;
    const a = ok[k], b = ok[k + 1];
    out[i] = a === i ? s[a] : s[a] + (s[b] - s[a]) * (i - a) / (b - a);
  }
  return out;
}

/** Kleinste-kwadratenfit van een veelterm (graad p) door (xs, ys), geeft functie terug. */
function polyfit(xs, ys, p) {
  const n = p + 1, A = Array.from({ length: n }, () => new Array(n + 1).fill(0));
  for (let r = 0; r < n; r++) {
    for (let c = 0; c < n; c++) A[r][c] = xs.reduce((s, x) => s + x ** (r + c), 0);
    A[r][n] = xs.reduce((s, x, i) => s + ys[i] * x ** r, 0);
  }
  for (let c = 0; c < n; c++) {               // Gauss-eliminatie met pivotering
    let piv = c; for (let r = c + 1; r < n; r++) if (Math.abs(A[r][c]) > Math.abs(A[piv][c])) piv = r;
    [A[c], A[piv]] = [A[piv], A[c]];
    for (let r = 0; r < n; r++) if (r !== c) { const f = A[r][c] / A[c][c]; for (let k = c; k <= n; k++) A[r][k] -= f * A[c][k]; }
  }
  const co = A.map((row, i) => row[n] / row[i]);
  return x => co.reduce((s, c, i) => s + c * x ** i, 0);
}

/** scipy.signal.savgol_filter(x, win, order), mode='interp'. */
function savgol(x, win, order) {
  const n = x.length, h = (win - 1) / 2;
  const xs = range(-h, h + 1);
  // coëfficiënten voor het midden: fit op eenheidsimpulsen
  const coef = xs.map((_, j) => polyfit(xs, xs.map((__, k) => (k === j ? 1 : 0)), order)(0));
  const out = new Array(n);
  for (let i = h; i < n - h; i++) { let s = 0; for (let j = 0; j < win; j++) s += coef[j] * x[i - h + j]; out[i] = s; }
  const xi = range(0, win);
  const f0 = polyfit(xi, x.slice(0, win), order), f1 = polyfit(xi, x.slice(n - win), order);
  for (let i = 0; i < h; i++) { out[i] = f0(i); out[n - h + i] = f1(win - h + i); }
  return out;
}
const odd = (n, lo = 5) => { n = Math.max(lo, pyRound(n)); return n % 2 ? n : n + 1; };
const smooth = (x, win, order = 2) => { win = odd(win); return x.length > win ? savgol(x, win, order) : x.slice(); };
/** np.gradient (randen eerste orde). */
const gradient = s => s.map((v, i) => i === 0 ? s[1] - s[0] : i === s.length - 1 ? s[i] - s[i - 1] : (s[i + 1] - s[i - 1]) / 2);

// ---------------------------------------------------------------- camera (camera.py)
const lineX = ([x1, y1], [x2, y2]) => { const a = (y2 - y1) / (x2 - x1); return [a, y1 - a * x1]; };

class Camera {
  constructor(calib, width, height) {
    const sw = width / calib.image_size[0], sh = height / calib.image_size[1];
    const S = p => [p[0] * sw, p[1] * sh];
    this.W = width; this.H = height; this.cx = width / 2; this.cy = height / 2;
    this.f = (width / 2) / Math.tan((calib.hfov_deg ?? 85.8) * Math.PI / 360);
    this.net_h = calib.net_height ?? 2.43;
    const bandH = calib.net_band_height ?? 1.0;
    const [a1, b1] = lineX(...calib.net_top_band.map(S)), [a2, b2] = lineX(...calib.net_bottom_band.map(S));
    const vx = (b2 - b1) / (a1 - a2); this.vp = [vx, a1 * vx + b1];
    this.pitch = Math.atan((this.cy - this.vp[1]) / this.f);
    const base = S(calib.post_base), top = [base[0], a1 * base[0] + b1], bottom = [base[0], a2 * base[0] + b2];
    const d1 = this.ray(...base), d2 = this.ray(...top);
    const B1 = scale(d1, -1 / d1[1]), r = Math.hypot(B1[0], B1[2]);
    const T1 = scale(d2, r / Math.hypot(d2[0], d2[2]));
    this.h = this.net_h / (T1[1] - B1[1]);
    this.B = scale(d1, -this.h / d1[1]);
    const dv = this.ray(...this.vp), nd = [-dv[0], 0, -dv[2]], nn = norm(nd);
    this.net_dir = scale(nd, 1 / nn);
    const d3 = this.ray(...bottom), P3 = scale(d3, Math.hypot(this.B[0], this.B[2]) / Math.hypot(d3[0], d3[2]));
    this.check_bottom = P3[1] + this.h;
    this.check_bottom_expected = this.net_h - bandH;
    this.antenna_dist = 0;
    if (calib.antenna) {
      const da = this.ray(...S(calib.antenna));
      // los [da_xz, -net_dir_xz] · [s, t] = B_xz op voor t
      const m00 = da[0], m01 = -this.net_dir[0], m10 = da[2], m11 = -this.net_dir[2], det = m00 * m11 - m01 * m10;
      this.antenna_dist = (m00 * this.B[2] - m10 * this.B[0]) / det;
    }
  }
  ray(u, v) {
    const dx = (u - this.cx) / this.f, dy = (v - this.cy) / this.f, c = Math.cos(this.pitch), s = Math.sin(this.pitch);
    return [dx, -dy * c - s, -dy * s + c];
  }
  floorPt(u, v, above = 0) { const d = this.ray(u, v); return scale(d, (-this.h + above) / d[1]); }
}

/** Controle zoals de pipeline: onderrand van het net mag hoogstens 8 cm afwijken. */
function checkCalib(calib) {
  const cam = new Camera(calib, calib.image_size[0], calib.image_size[1]);
  const dev = cam.check_bottom - cam.check_bottom_expected;
  const ok = Number.isFinite(cam.h) && cam.h > 0 && Number.isFinite(dev);
  return { cam, camera_height: cam.h, pitch_deg: cam.pitch * 180 / Math.PI, bottom_band: cam.check_bottom,
           bottom_band_expected: cam.check_bottom_expected, deviation: dev, ok: ok && Math.abs(dev) <= 0.08, valid: ok };
}

// ---------------------------------------------------------------- reconstructie (reconstruct.py)
const JOINTS = ['nose', 'l_eye', 'r_eye', 'l_ear', 'r_ear', 'l_shoulder', 'r_shoulder', 'l_elbow', 'r_elbow',
  'l_wrist', 'r_wrist', 'l_hip', 'r_hip', 'l_knee', 'r_knee', 'l_ankle', 'r_ankle'];
const SIDE = [0, .03, -.03, .07, -.07, .18, -.18, .2, -.2, .2, -.2, .1, -.1, .1, -.1, .1, -.1];
const PAIR = { 1: 2, 2: 1, 3: 4, 4: 3, 5: 6, 6: 5, 7: 8, 8: 7, 9: 10, 10: 9, 11: 12, 12: 11, 13: 14, 14: 13, 15: 16, 16: 15 };
const ANKLE_H = 0.08, G = 9.81;
const nz = v => (Number.isNaN(v) ? 0 : v);

/** kp: array N x 17 x [u, v, conf] (NaN = niet gevonden). Geeft {uv, first, last}. */
function cleanKeypoints(kp, fps) {
  const N = kp.length, core = [5, 6, 11, 12, 13, 14, 15, 16];
  const conf = kp.map(f => f.map(p => nz(p[2])));
  const full = kp.map((f, i) => Math.min(...core.map(j => conf[i][j])) > 0.6 && Math.min(...core.map(j => nz(f[j][0]))) > 25);
  if (!full.some(Boolean)) throw new Error('De speler staat in geen enkel frame volledig in beeld.');
  const first = full.indexOf(true), last = full.lastIndexOf(true);
  const uv = kp.map((f, i) => f.map((p, j) => (conf[i][j] < 0.3 ? [NaN, NaN] : [p[0], p[1]])));
  for (const [j, o] of Object.entries(PAIR))
    for (let i = 0; i < N; i++) if (conf[i][j] < 0.3 && conf[i][o] >= 0.3) uv[i][j] = [kp[i][o][0], kp[i][o][1]];
  for (let j = 0; j < 17; j++) for (let c = 0; c < 2; c++) {
    let s = uv.map(f => f[j][c]);
    if (s.filter(v => !Number.isNaN(v)).length < 2) continue;
    s = interpNaN(s);
    const sm = smooth(s.slice(first, last + 1), fps * 0.12);
    for (let i = first; i <= last; i++) s[i] = sm[i - first];
    s.forEach((v, i) => { uv[i][j][c] = v; });
  }
  return { uv, first, last };
}

function reconstruct(kp, balls, cam, fps, hand = 'right', tail = 0.5) {
  const { uv, first, last } = cleanKeypoints(kp, fps);
  const N = kp.length;
  const sec = s => Math.max(1, pyRound(s * fps));
  const WR = hand === 'right' ? 10 : 9;

  // ---- fasen ----
  const ank = uv.map(f => Math.max(f[15][1], f[16][1]));
  const hipv = uv.map(f => (f[11][1] + f[12][1]) / 2);
  const peak = first + argmin(hipv.slice(first, last + 1));
  const a0 = Math.max(first, peak - sec(0.6)), a1 = Math.max(first + 1, peak - sec(0.4));
  const b0 = Math.min(last - 1, peak + sec(0.4)), b1 = Math.min(last, peak + sec(0.6));
  const refPre = median(ank.slice(a0, a1)), refPost = median(ank.slice(b0, b1));
  const px = 0.02 * cam.H;
  let tko = peak; while (tko > first && ank[tko] < refPre - px) tko--;
  let land = peak; while (land < last && ank[land] < refPost - 0.75 * px) land++;
  if (land - tko < sec(0.2)) throw new Error('Geen sprong gevonden (vlucht korter dan 0,2 s).');

  // ---- looplijn ----
  const fl = uv.map(f => [15, 16].map(j => cam.floorPt(f[j][0], f[j][1], ANKLE_H)));
  const low = uv.map((f, i) => [15, 16].map(j => ank[i] - f[j][1] < 1.25 * px));
  const base = uv.map((_, i) => {
    const cnt = low[i][0] + low[i][1];
    if (cnt === 0 || (i > tko && i < land) || i < first) return [NaN, NaN, NaN];
    return [0, 1, 2].map(c => (fl[i][0][c] * low[i][0] + fl[i][1][c] * low[i][1]) / cnt);
  });
  for (const c of [0, 2]) {
    const s2 = interpNaN(base.map(b => b[c]));
    if (tko - first > sec(0.4)) { const sm = smooth(s2.slice(first, tko), fps * 0.35); sm.forEach((v, k) => { s2[first + k] = v; }); }
    if (N - land > sec(0.35)) { const sm = smooth(s2.slice(land + 1), fps * 0.25); sm.forEach((v, k) => { s2[land + 1 + k] = v; }); }
    s2.forEach((v, i) => { base[i][c] = v; });
  }
  base.forEach(b => { b[1] = -cam.h; });
  const hd = [0, 2].map(c => gradient(base.map(b => b[c])));
  for (let c = 0; c < 2; c++) { const sm = smooth(hd[c].slice(first), fps * 0.7, 1); sm.forEach((v, k) => { hd[c][first + k] = v; }); }
  const dLT = [base[land][0] - base[tko][0], base[land][2] - base[tko][2]];
  for (let i = tko; i < N; i++) { hd[0][i] = dLT[0]; hd[1][i] = dLT[1]; }
  const bad = range(0, N).map(i => Math.hypot(hd[0][i], hd[1][i]) < 1e-3);
  for (let c = 0; c < 2; c++) hd[c] = interpNaN(hd[c].map((v, i) => (bad[i] ? NaN : v)));
  const left = range(0, N).map(i => { const n = Math.hypot(hd[0][i], hd[1][i]); return [-hd[1][i] / n, 0, hd[0][i] / n]; });

  // ---- keypoints naar 3D (camerawereld) ----
  const P = range(0, N).map(() => null);
  for (let i = first; i < N; i++) {
    const n = left[i];
    P[i] = uv[i].map((p, j) => {
      const d = cam.ray(p[0], p[1]), Q = base[i].map((b, c) => b + SIDE[j] * n[c]);
      return scale(d, dot(Q, n) / dot(d, n));
    });
  }

  // ---- naar terreincoördinaten ----
  const nd = cam.net_dir;
  let perp = [nd[2], 0, -nd[0]];
  if (dot(sub(base[tko], cam.B), perp) > 0) perp = scale(perp, -1);
  // det([perp, up, nd]) < 0 -> zs = 1 (camerawereld is gespiegeld)
  const det = perp[0] * (1 * nd[2] - 0 * nd[1]) - perp[1] * (0 * nd[2] - 0 * nd[0]) + perp[2] * (0 * nd[1] - 1 * nd[0]);
  const zs = det < 0 ? 1 : -1, ANT = cam.antenna_dist;
  const W = p => { const q = sub(p, cam.B); return [dot(q, perp), p[1] + cam.h, zs * (dot(q, nd) - ANT - 4.5)]; };
  const Pw = P.map(f => (f ? f.map(W) : null));

  // ---- bal en slagmoment ----
  let con = tko + argmin(range(tko, land).map(i => uv[i][WR][1]));
  const bx = {}; balls.forEach((b, i) => { if (b && i >= first) bx[i] = b[0]; });
  for (let i = tko; i < land; i++) {
    if ([i - 1, i, i + 1].every(k => k in bx)) {
      const v0 = bx[i] - bx[i - 1], v1 = bx[i + 1] - bx[i];
      if (v0 * v1 < 0 && Math.abs(v1 - v0) > 3) { con = i; break; }
    }
  }
  const ballw = new Array(N).fill(null);
  const nC = left[con], QC = P[con][WR];
  balls.forEach((b, i) => {
    if (!b || i < first) return;
    const d = cam.ray(b[0], b[1]), t = dot(QC, nC) / dot(d, nC);
    if (t > 0) ballw[i] = W(scale(d, t)).map(r3);
  });

  // ---- metingen ----
  const pel = Pw.map(f => (f ? [0, 1, 2].map(c => (f[11][c] + f[12][c]) / 2) : null));
  const kang = (i, s) => {
    const h = Pw[i][11 + s], k = Pw[i][13 + s], a = Pw[i][15 + s], u = sub(h, k), w = sub(a, k);
    return Math.acos(Math.min(1, Math.max(-1, dot(u, w) / norm(u) / norm(w)))) * 180 / Math.PI;
  };
  const pk = tko + argmax(range(tko, land).map(i => pel[i][1]));
  const stance = [];
  for (let i = Math.max(first, tko - sec(0.5)); i <= tko; i++) for (const s of [0, 1]) if (low[i][s]) stance.push([kang(i, s), i]);
  stance.sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  const [penK, pen] = stance.length ? stance[0] : [null, Math.max(first, tko - sec(0.15))];
  const lnd = [];
  for (let i = land; i < Math.min(N, land + sec(0.4)); i++) for (const s of [0, 1]) if (low[i][s]) lnd.push(kang(i, s));
  const handp = Pw[con][WR];
  const look = sec(0.4), j0 = Math.max(first, tko - look);
  const appr = Math.hypot(base[tko][0] - base[j0][0], base[tko][2] - base[j0][2]) / (Math.min(look, tko - first) / fps);
  const flight = (land - tko) / fps;
  const M = {
    jump_height: r2(G * flight ** 2 / 8),
    pelvis_rise: r2(pel[pk][1] - pel[tko][1]),
    contact_height: r2(handp[1] + 0.1),
    approach_speed: r2(appr),
    flight_time: r2(flight),
    landing_knee: lnd.length ? pyRound(Math.min(...lnd)) : null,
    contact_to_net: r2(-handp[0]),
    broad_jump: r2(Math.hypot(base[land][0] - base[tko][0], base[land][2] - base[tko][2])),
  };
  if (penK != null) M.penultimate_knee = pyRound(penK);
  const after = range(con + 1, con + sec(0.13)).filter(i => i < N && ballw[i]);
  if (after.length >= 2 && after[after.length - 1] > after[0]) {
    const a = after[0], b = after[after.length - 1];
    M.ball_speed = pyRound(norm(sub(ballw[b], ballw[a])) / ((b - a) / fps) * 3.6);
  }
  Object.keys(M).forEach(k => { if (M[k] == null || !Number.isFinite(M[k])) delete M[k]; });

  const end = Math.min(last + 1, land + sec(tail));
  const T = i => r3((i - first) / fps);
  const bones = { thigh: [11, 13], shank: [13, 15], upper_arm: [6, 8], forearm: [8, 10], trunk: [6, 12] };
  const seg = Object.fromEntries(Object.entries(bones).map(([k, [a, b]]) =>
    [k, r3(median(range(first, end).map(i => norm(sub(Pw[i][a], Pw[i][b])))))]));
  const fwd = cam.ray(cam.cx, cam.cy);
  const data = {
    meta: { fps: r3(fps), net_height: cam.net_h, post_z: r2(4.5 + ANT), antenna_z: 4.5, first_frame: first,
            camera: { pos: W([0, 0, 0]).map(r3), look: W(scale(fwd, 6)).map(r3),
                      vfov: Math.round(2 * Math.atan(cam.cy / cam.f) * 1800 / Math.PI) / 10 } },
    joints: JOINTS,
    frames: range(first, end).map(i => Pw[i].map(p => p.map(r3))),
    ball: ballw.slice(first, end),
    events: [{ name: 'Remstap', t: T(pen) }, { name: 'Afsprong', t: T(tko) },
             { name: 'Balcontact', t: T(con) }, { name: 'Landing', t: T(land) }],
    metrics: M,
  };
  const confs = []; for (let i = first; i < end; i++) kp[i].forEach(p => { if (!Number.isNaN(p[2])) confs.push(p[2]); });
  const report = { frames: [first, end], takeoff: tko, contact: con, landing: land, segments: seg,
                   camera_height: r3(cam.h), bottom_band: r3(cam.check_bottom),
                   bottom_band_expected: r3(cam.check_bottom_expected),
                   pose_conf: r2(confs.reduce((s, v) => s + v, 0) / confs.length) };
  return { data, report };
}

// ---------------------------------------------------------------- bal (detect.py: detect_ball)
/** Gele bal via kleur op één frame (RGBA ImageData-achtig object {data, width, height}).
 *  state = {prev: [[x, y], i] | null} wordt tussen frames doorgegeven. */
function detectBallFrame(img, kpFrame, i, state, opt = {}) {
  const lo = opt.lo || [14, 150, 110], hi = opt.hi || [32, 255, 255];
  const { width: w, height: h, data } = img;
  const mask = new Uint8Array(w * h);
  const floorY = Math.floor(opt.floorY ?? h * 0.74);
  for (let y = 0; y < Math.min(h, floorY); y++) for (let x = 0; x < w; x++) {
    const p = (y * w + x) * 4, r = data[p], g = data[p + 1], b = data[p + 2];
    const v = Math.max(r, g, b); if (v < lo[2]) continue;
    const mn = Math.min(r, g, b), d = v - mn;
    const s = v === 0 ? 0 : Math.round(255 * d / v); if (s < lo[1] || s > hi[1]) continue;
    if (d === 0) continue;
    let hh = v === r ? 60 * (g - b) / d : v === g ? 120 + 60 * (b - r) / d : 240 + 60 * (r - g) / d;
    if (hh < 0) hh += 360;
    hh = Math.round(hh / 2);
    if (hh >= lo[0] && hh <= hi[0]) mask[y * w + x] = 255;
  }
  const rad = Math.trunc(h * 0.05);
  for (let j = 0; j < 5; j++) {                 // gezicht van de speler wegmaskeren
    const p = kpFrame && kpFrame[j]; if (!p || Number.isNaN(p[0]) || !(p[2] > 0.3)) continue;
    const cx = Math.trunc(p[0]), cy = Math.trunc(p[1]);
    for (let y = Math.max(0, cy - rad); y <= Math.min(h - 1, cy + rad); y++)
      for (let x = Math.max(0, cx - rad); x <= Math.min(w - 1, cx + rad); x++)
        if ((x - cx) ** 2 + (y - cy) ** 2 <= rad * rad) mask[y * w + x] = 0;
  }
  // opening 3x3 (erosie dan dilatatie; randen tellen niet mee)
  const er = new Uint8Array(w * h);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    if (!mask[y * w + x]) continue;
    let ok = 1;
    for (let dy = -1; dy <= 1 && ok; dy++) for (let dx = -1; dx <= 1; dx++) {
      const yy = y + dy, xx = x + dx;
      if (yy >= 0 && yy < h && xx >= 0 && xx < w && !mask[yy * w + xx]) { ok = 0; break; }
    }
    er[y * w + x] = ok;
  }
  const op = new Uint8Array(w * h);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    if (!er[y * w + x]) continue;
    for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) {
      const yy = y + dy, xx = x + dx; if (yy >= 0 && yy < h && xx >= 0 && xx < w) op[yy * w + xx] = 1;
    }
  }
  // samenhangende componenten (8-buren)
  const lab = new Int32Array(w * h), stack = [];
  let best = null, nlab = 0;
  for (let s0 = 0; s0 < w * h; s0++) {
    if (!op[s0] || lab[s0]) continue;
    nlab++; lab[s0] = nlab; stack.push(s0);
    let a = 0, sx = 0, sy = 0, x0 = w, y0 = h, x1 = -1, y1 = -1;
    while (stack.length) {
      const q = stack.pop(), x = q % w, y = (q - x) / w;
      a++; sx += x; sy += y; if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y;
      for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) {
        const yy = y + dy, xx = x + dx; if (yy < 0 || yy >= h || xx < 0 || xx >= w) continue;
        const n = yy * w + xx; if (op[n] && !lab[n]) { lab[n] = nlab; stack.push(n); }
      }
    }
    const bw = x1 - x0 + 1, bh = y1 - y0 + 1, cen = [sx / a, sy / a];
    if (a < 25 || a > 9000 || !(bw / bh > 0.45 && bw / bh < 2.2) || a / (bw * bh) < 0.4) continue;
    const prev = state.prev;
    const d = prev == null ? 0 : Math.hypot(cen[0] - prev[0][0], cen[1] - prev[0][1]) / Math.max(1, i - prev[1]);
    if (prev != null && i - prev[1] < 6 && d > 140) continue;
    const score = a - 2 * d;
    if (best == null || score > best[0]) best = [score, cen, a];
  }
  if (!best) return null;
  state.prev = [best[1], i];
  return [Math.round(best[1][0] * 10) / 10, Math.round(best[1][1] * 10) / 10, best[2]];
}

// ---------------------------------------------------------------- YOLO-pose (detect.py: detect_pose)
/** Letterbox zoals Ultralytics (rechthoekig, opvulling tot een veelvoud van 32, grijs 114). */
function letterboxShape(w, h, imgsz, stride = 32) {
  const r = Math.min(imgsz / h, imgsz / w);
  const nw = Math.round(w * r), nh = Math.round(h * r);
  const W = Math.ceil(nw / stride) * stride, H = Math.ceil(nh / stride) * stride;
  const left = Math.round((W - nw) / 2 - 0.1), top = Math.round((H - nh) / 2 - 0.1);
  return { r, nw, nh, W, H, left, top };
}

/** RGBA-pixels van het letterbox-canvas (W x H) naar een CHW-tensor in [0, 1]. */
function toCHW(rgba, W, H) {
  const n = W * H, out = new Float32Array(3 * n);
  for (let i = 0; i < n; i++) { out[i] = rgba[4 * i] / 255; out[n + i] = rgba[4 * i + 1] / 255; out[2 * n + i] = rgba[4 * i + 2] / 255; }
  return out;
}

/** Uitvoer [1, 56, A] -> personen [{box:[x1,y1,x2,y2], score, kp:[[u,v,c] x17]}] in framepixels. */
function decodePose(out, A, lb, conf = 0.25, iou = 0.7, maxDet = 300) {
  const cand = [];
  for (let a = 0; a < A; a++) {
    const s = out[4 * A + a]; if (s <= conf) continue;
    const cx = out[a], cy = out[A + a], bw = out[2 * A + a], bh = out[3 * A + a];
    cand.push({ a, s, box: [cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2] });
  }
  cand.sort((p, q) => q.s - p.s);
  const keep = [];
  const area = b => Math.max(0, b[2] - b[0]) * Math.max(0, b[3] - b[1]);
  for (const c of cand) {
    if (keep.length >= maxDet) break;
    if (keep.every(k => {
      const ix = Math.max(0, Math.min(c.box[2], k.box[2]) - Math.max(c.box[0], k.box[0]));
      const iy = Math.max(0, Math.min(c.box[3], k.box[3]) - Math.max(c.box[1], k.box[1]));
      const inter = ix * iy; return inter / (area(c.box) + area(k.box) - inter + 1e-7) <= iou;
    })) keep.push(c);
  }
  const ux = x => (x - lb.left) / lb.r, uy = y => (y - lb.top) / lb.r;
  return keep.map(c => ({
    score: c.s,
    box: [ux(c.box[0]), uy(c.box[1]), ux(c.box[2]), uy(c.box[3])],
    kp: range(0, 17).map(j => [ux(out[(5 + 3 * j) * A + c.a]), uy(out[(6 + 3 * j) * A + c.a]), out[(7 + 3 * j) * A + c.a]]),
  }));
}

/** Volgt de aanvaller: eerst de grootste persoon, daarna telkens de dichtstbijzijnde. */
function makeTracker() {
  let prev = null;
  return persons => {
    if (!persons.length) return null;
    const c = persons.map(p => [(p.box[0] + p.box[2]) / 2, (p.box[1] + p.box[3]) / 2]);
    let k;
    if (prev == null) k = argmax(persons.map(p => (p.box[2] - p.box[0]) * (p.box[3] - p.box[1])));
    else k = argmin(c.map(q => Math.hypot(q[0] - prev[0], q[1] - prev[1])));
    prev = c[k];
    return persons[k].kp;
  };
}

// ---------------------------------------------------------------- browser: video, model en pijplijn
const ORT_VERSION = '1.31.1';
const ORT_CDN = `https://cdn.jsdelivr.net/npm/onnxruntime-web@${ORT_VERSION}/dist/`;
const MODEL_FALLBACK = 'https://i-ludus.github.io/volley3d/models/';
const COMMON_FPS = [23.976, 24, 25, 29.97, 30, 48, 50, 59.94, 60, 90, 100, 119, 119.88, 120, 200, 239.76, 240];

function loadScript(src) {
  return new Promise((res, rej) => { const s = document.createElement('script'); s.crossOrigin = 'anonymous'; s.src = src; s.onload = res; s.onerror = () => rej(new Error(`Kon ${src} niet laden`)); document.head.appendChild(s); });
}

async function fetchModel(name, onProgress) {
  const urls = [`models/${name}`, MODEL_FALLBACK + name];
  let lastErr;
  for (const url of urls) {
    try {
      const res = await fetch(url); if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const total = +res.headers.get('content-length') || 0, reader = res.body.getReader(), parts = [];
      let got = 0;
      for (;;) { const { done, value } = await reader.read(); if (done) break; parts.push(value); got += value.length; if (onProgress && total) onProgress(got / total); }
      const buf = new Uint8Array(got); let o = 0; for (const p of parts) { buf.set(p, o); o += p.length; }
      return buf;
    } catch (e) { lastErr = e; }
  }
  throw new Error(`Model ${name} niet gevonden (${lastErr && lastErr.message})`);
}

/** Laadt ONNX Runtime Web en het model. Probeert WebGPU, valt terug op WebAssembly. */
async function loadModel(name, onProgress) {
  if (!root.ort) await loadScript(ORT_CDN + 'ort.webgpu.min.js');
  const ort = root.ort;
  ort.env.wasm.wasmPaths = ORT_CDN;
  ort.env.wasm.numThreads = root.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;
  const bytes = await fetchModel(name, onProgress);
  const tries = [];
  if (navigator.gpu) tries.push('webgpu');
  tries.push('wasm');
  let err;
  for (const ep of tries) {
    try { const session = await ort.InferenceSession.create(bytes, { executionProviders: [ep], graphOptimizationLevel: 'all' }); return { ort, session, backend: ep }; }
    catch (e) { err = e; }
  }
  throw err;
}

const waitEvent = (el, ev) => new Promise((res, rej) => {
  const ok = () => { el.removeEventListener('error', bad); res(); };
  const bad = () => { el.removeEventListener(ev, ok); rej(new Error('Video kan niet gelezen worden in deze browser.')); };
  el.addEventListener(ev, ok, { once: true }); el.addEventListener('error', bad, { once: true });
});

/** Naar tijd t springen. waitFrame: ook wachten tot het beeld getoond is (voor de kalibratieweergave). */
async function seekTo(video, t, waitFrame = false) {
  if (Math.abs(video.currentTime - t) < 1e-6 && video.readyState >= 2) return;
  const p = waitEvent(video, 'seeked'); video.currentTime = t; await p;
  if (waitFrame && video.requestVideoFrameCallback) await new Promise(r => { let done = false; const fin = () => { if (!done) { done = true; r(); } }; video.requestVideoFrameCallback(fin); setTimeout(fin, 120); });
}

/** Beeldfrequentie schatten: korte stukjes vertraagd afspelen en de kleinste stap in mediaTime nemen. */
async function estimateFps(video) {
  if (!video.requestVideoFrameCallback) return null;
  const times = [];
  const t0 = video.currentTime, muted = video.muted;
  video.muted = true; video.playbackRate = 0.25;
  await new Promise(res => {
    let n = 0;
    const cb = (_, m) => { times.push(m.mediaTime); if (++n < 40) video.requestVideoFrameCallback(cb); else res(); };
    video.requestVideoFrameCallback(cb);
    video.play().catch(res);
    setTimeout(res, 4000);
  });
  video.pause(); video.playbackRate = 1; video.muted = muted;
  await seekTo(video, t0, true);
  const d = []; for (let i = 1; i < times.length; i++) { const x = times[i] - times[i - 1]; if (x > 1e-4) d.push(x); }
  if (d.length < 5) return null;
  d.sort((a, b) => a - b);
  const raw = 1 / median(d.slice(0, Math.max(3, Math.floor(d.length / 3))));
  const near = COMMON_FPS.reduce((a, b) => (Math.abs(b - raw) < Math.abs(a - raw) ? b : a));
  if (Math.abs(near - raw) / raw < 0.003) return near;
  return Math.abs(Math.round(raw) - raw) / raw < 0.001 ? Math.round(raw) : Math.round(raw * 100) / 100;
}

/**
 * Volledige verwerking in de browser.
 * opts: {video (HTMLVideoElement, geladen), calib, vfps, start, end, width=1920, model, imgsz, hand,
 *        title, source, onProgress(stage, frac, msg), signal (AbortSignal)}
 * Geeft {data, report, kp, balls, frameTimes} terug; data is een smash3d.json-object.
 */
async function analyse(opts) {
  const { video, calib, vfps } = opts;
  const prog = opts.onProgress || (() => {});
  const width = opts.width || 1920, imgsz = opts.imgsz || 960, model = opts.model || 'yolo11s-pose.onnx';
  const step = opts.step || Math.max(1, pyRound(vfps / 60)), fps = vfps / step;
  const H = Math.round(video.videoHeight * width / video.videoWidth / 2) * 2;
  const t0 = Math.max(0, opts.start || 0), t1 = Math.min(video.duration, opts.end || video.duration);
  const times = [];
  // frame k van de video staat in [k/vfps, (k+1)/vfps); we zoeken het midden op
  for (let k = Math.ceil(t0 * vfps); (k + 0.5) / vfps < t1; k += step) times.push((k + 0.5) / vfps);
  if (times.length < 10) throw new Error('Te weinig beelden in het gekozen stuk.');

  prog('model', 0, `model ${model} laden ...`);
  const { ort, session, backend } = await loadModel(model, f => prog('model', f, null));
  prog('model', 1, `model geladen (${backend === 'webgpu' ? 'WebGPU' : 'WebAssembly, trager'})`);

  const frame = document.createElement('canvas'); frame.width = width; frame.height = H;
  const fctx = frame.getContext('2d', { willReadFrequently: true });
  const lb = letterboxShape(width, H, imgsz);
  const box = document.createElement('canvas'); box.width = lb.W; box.height = lb.H;
  const bctx = box.getContext('2d', { willReadFrequently: true });
  // kleine JPEG-kopie van elk verwerkt beeld: de viewer speelt die af in plaats van de originele video,
  // want springen in een 4K-video met lange GOP is te traag om synchroon te blijven (zelfde idee als footage.mp4)
  const thumbW = Math.min(960, width), thumbH = Math.round(H * thumbW / width);
  const thumb = document.createElement('canvas'); thumb.width = thumbW; thumb.height = thumbH;
  const tctx = thumb.getContext('2d');
  const track = makeTracker(), ballState = { prev: null };
  const kp = [], balls = [], frames = [];
  const inName = session.inputNames[0], outName = session.outputNames[0];
  const tStart = performance.now();
  video.pause();
  for (let i = 0; i < times.length; i++) {
    if (opts.signal && opts.signal.aborted) throw new DOMException('Gestopt', 'AbortError');
    await seekTo(video, times[i]);
    fctx.drawImage(video, 0, 0, width, H);
    bctx.fillStyle = 'rgb(114,114,114)'; bctx.fillRect(0, 0, lb.W, lb.H);
    bctx.drawImage(frame, lb.left, lb.top, lb.nw, lb.nh);
    const input = new ort.Tensor('float32', toCHW(bctx.getImageData(0, 0, lb.W, lb.H).data, lb.W, lb.H), [1, 3, lb.H, lb.W]);
    const res = await session.run({ [inName]: input });
    const o = res[outName], A = o.dims[2];
    const k = track(decodePose(o.data, A, lb));
    kp.push(k || range(0, 17).map(() => [NaN, NaN, NaN]));
    balls.push(detectBallFrame(fctx.getImageData(0, 0, width, H), k, i, ballState));
    tctx.drawImage(frame, 0, 0, thumbW, thumbH);
    frames.push(await new Promise(r => thumb.toBlob(r, 'image/jpeg', 0.85)));
    if (o.dispose) o.dispose();
    const el = (performance.now() - tStart) / 1000, eta = el / (i + 1) * (times.length - i - 1);
    prog('pose', (i + 1) / times.length, null, { i: i + 1, n: times.length, eta, kp: kp[i], ball: balls[i], t: times[i] });
  }
  if (session.release) session.release();

  prog('reconstruct', null, 'reconstructie ...');
  const cam = new Camera(calib, width, H);
  const { data, report } = reconstruct(kp, balls, cam, fps, opts.hand || 'right');
  data.meta.title = opts.title || 'Smash';
  data.meta.source = opts.source || 'Eigen opname';
  data.meta.video_fps = vfps;
  data.meta.report = { ...report, step, video_fps: Math.round(vfps * 1000) / 1000 };
  const [f0, f1] = report.frames;
  frames.forEach((_, i) => { if (i < f0 || i >= f1) frames[i] = null; });   // alleen het stuk dat de viewer toont
  prog('done', 1, 'klaar');
  return { data, report, kp, balls, frames, frameTimes: times, width, height: H, backend };
}

const api = { Camera, checkCalib, cleanKeypoints, reconstruct, detectBallFrame, decodePose, letterboxShape, toCHW,
              makeTracker, savgol, interpNaN, pyRound, estimateFps, seekTo, loadModel, analyse, JOINTS,
              MODELS: ['yolo11n-pose.onnx', 'yolo11s-pose.onnx'] };
if (typeof module === 'object' && module.exports) module.exports = api;
else root.Volley3D = api;
})(typeof window !== 'undefined' ? window : globalThis);
