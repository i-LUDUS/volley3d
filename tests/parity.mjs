// Vergelijkt de JavaScript-reconstructie (viewer/volley3d.js) met de Python-pipeline op dezelfde 2D-invoer.
//   python tests/export_parity.py out/ > /tmp/in.json   (pose2d.npy + ball2d.json van een run)
//   node tests/parity.mjs /tmp/in.json examples/calib.json out/smash3d.json
import { readFileSync } from 'node:fs';
import { createRequire } from 'node:module';
const V = createRequire(import.meta.url)('../viewer/volley3d.js');
const [inp, calibPath, refPath] = process.argv.slice(2);
const { kp, balls, width = 1920, height = 1080 } = JSON.parse(readFileSync(inp, 'utf8'));
const calib = JSON.parse(readFileSync(calibPath, 'utf8'));
const ref = JSON.parse(readFileSync(refPath, 'utf8'));
const K = kp.map(f => f.map(p => p.map(v => (v == null ? NaN : v))));
const cam = new V.Camera(calib, width, height);
const { data, report } = V.reconstruct(K, balls, cam, ref.meta.fps * 1, 'right');
let fail = 0;
const near = (name, a, b, tol) => { const ok = Math.abs(a - b) <= tol; if (!ok) fail++; console.log(`${ok ? 'ok  ' : 'FOUT'} ${name}: js ${a}  py ${b}`); };
for (const k of Object.keys(ref.metrics)) near(`metrics.${k}`, data.metrics[k], ref.metrics[k], k.endsWith('knee') || k === 'ball_speed' ? 1 : 0.011);
ref.events.forEach((e, i) => near(`event ${e.name}`, data.events[i].t, e.t, 1e-3));
near('aantal frames', data.frames.length, ref.frames.length, 0);
let maxd = 0;
ref.frames.forEach((f, i) => f.forEach((p, j) => p.forEach((v, c) => { maxd = Math.max(maxd, Math.abs(v - data.frames[i][j][c])); })));
near('max. verschil keypoints (m)', maxd, 0, 0.002);
['camera_height', 'bottom_band'].forEach(k => near(k, report[k], ref.meta.report[k], 1e-3));
console.log(fail ? `${fail} verschil(len)` : 'gelijk aan Python');
process.exit(fail ? 1 : 0);
