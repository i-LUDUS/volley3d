"""Genereert gesimuleerde 3D-posedata van een volleybalsmash (rechtshandige aanvaller).

Assen: x = richting net (net op x=0), y = omhoog, z = zijwaarts. Eenheden: meter.
Uitvoer: spike.json in het formaat dat de viewer leest (COCO-17 keypoints per frame).
"""
import json, math, sys
import numpy as np
from scipy.interpolate import PchipInterpolator

FPS = 30
JOINTS = ["nose", "l_eye", "r_eye", "l_ear", "r_ear", "l_shoulder", "r_shoulder",
          "l_elbow", "r_elbow", "l_wrist", "r_wrist", "l_hip", "r_hip",
          "l_knee", "r_knee", "l_ankle", "r_ankle"]
L = dict(thigh=0.45, shank=0.44, trunk=0.52, neck=0.22, ua=0.31, fa=0.30, hipw=0.11, shw=0.19)

# t, pelvis_x, contact, trunk, Lthigh, Lshank, Rthigh, Rshank, Lua, Lfa, Rua, Rfa  (graden)
K = [
    (0.00, -4.20, "LR", 15, 15, -10, 15, -10, 20, 50, 20, 50),
    (0.35, -3.75, "LR", 18, 25, 10, -20, -40, 30, 50, -10, 10),
    (0.75, -2.70, "R", 25, -25, -55, 35, 15, -55, -35, -60, -40),
    (1.00, -1.75, "LR", 40, 45, -5, 55, 0, -85, -70, -85, -70),
    (1.20, -1.30, "LR", 12, -5, -12, -2, -10, 150, 160, 145, 160),
    (1.25, -1.20, "none", 8, 0, -25, 0, -25, 165, 170, 160, 170),
    (1.45, -0.92, "none", -12, 15, -55, 10, -60, 165, 170, 165, 235),
    (1.58, -0.80, "none", 22, 25, -25, 25, -20, 45, 60, 170, 172),
    (1.75, -0.68, "none", 30, 22, -5, 22, -5, 20, 40, 60, 50),
    (1.95, -0.58, "LR", 20, 20, 0, 22, 2, 25, 45, 40, 50),
    (2.15, -0.52, "LR", 38, 62, -28, 60, -30, 30, 60, 30, 60),
    (2.70, -0.55, "LR", 15, 15, -10, 15, -10, 20, 50, 20, 50),
]
T_OFF, T_CONTACT, T_LAND = 1.25, 1.58, 1.95

for i,k in enumerate(K): K[i] = (k[0], k[1] - 0.22) + k[2:]
kt = np.array([k[0] for k in K])
vals = np.array([k[1:2] + k[3:] for k in K], dtype=float)  # pelvis_x + 10 hoeken
interp = PchipInterpolator(kt, vals, axis=0)
times = np.arange(0, kt[-1] + 1e-9, 1 / FPS)

def rad(d): return math.radians(d)

def legs(a_thigh, a_shank):
    knee = np.array([L["thigh"] * math.sin(rad(a_thigh)), -L["thigh"] * math.cos(rad(a_thigh))])
    ankle = knee + [L["shank"] * math.sin(rad(a_shank)), -L["shank"] * math.cos(rad(a_shank))]
    return knee, ankle

def contact_at(t):
    c = K[0][2]
    for k in K:
        if k[0] <= t + 1e-9: c = k[2]
    return c

# eerste pas: bekkenhoogte uit voetcontact
raw = []
for t in times:
    v = interp(t)
    px, tr, lt, ls, rt, rs, lua, lfa, rua, rfa = v
    lk, la = legs(lt, ls); rk, ra = legs(rt, rs)
    c = contact_at(t)
    feet = {"L": la[1], "R": ra[1]}
    if c == "none":
        py = None
    else:
        py = 0.07 - min(feet[s] for s in c)
    raw.append([t, px, py, v])

# vlucht: ballistisch tussen afsprong en landing
y0 = min(raw, key=lambda r: abs(r[0] - 1.2))[2]
y1 = min((r for r in raw if r[2] is not None), key=lambda r: abs(r[0] - T_LAND))[2]
H = 9.81 * (T_LAND - T_OFF + 0.05) ** 2 / 8
for r in raw:
    t = r[0]
    if 1.2 < t < T_LAND:
        s = (t - 1.2) / (T_LAND - 1.2)
        r[2] = y0 + (y1 - y0) * s + 4 * H * s * (1 - s)
ys = np.array([r[2] for r in raw])
sm = ys.copy()
for i in range(len(ys)):  # lichte smoothing buiten de vlucht
    if not (1.2 < times[i] < T_LAND):
        sm[i] = ys[max(0, i - 2):i + 3].mean()
ys = sm

frames = []
for (t, px, _, v), py in zip(raw, ys):
    _, tr, lt, ls, rt, rs, lua, lfa, rua, rfa = v
    pel = np.array([px, py])
    def P(xy, z): return [round(float(xy[0]), 4), round(float(xy[1]), 4), round(z, 4)]
    lk, la = legs(lt, ls); rk, ra = legs(rt, rs)
    sh = pel + [L["trunk"] * math.sin(rad(tr)), L["trunk"] * math.cos(rad(tr))]
    head = sh + [L["neck"] * math.sin(rad(tr * 0.6)), L["neck"] * math.cos(rad(tr * 0.6))]
    def arm(ua, fa):
        el = sh + [L["ua"] * math.sin(rad(ua)), -L["ua"] * math.cos(rad(ua))]
        wr = el + [L["fa"] * math.sin(rad(fa)), -L["fa"] * math.cos(rad(fa))]
        return el, wr
    le, lw = arm(lua, lfa); re, rw = arm(rua, rfa)
    f = [
        P(head + [0.09, 0], 0), P(head + [0.07, 0.04], 0.035), P(head + [0.07, 0.04], -0.035),
        P(head + [0, 0.02], 0.075), P(head + [0, 0.02], -0.075),
        P(sh, L["shw"]), P(sh, -L["shw"]),
        P(le, L["shw"] + 0.05), P(re, -L["shw"] - 0.07), P(lw, L["shw"] + 0.04), P(rw, -L["shw"] - 0.09),
        P(pel, L["hipw"]), P(pel, -L["hipw"]),
        P(pel + lk, L["hipw"] + 0.01), P(pel + rk, -L["hipw"] - 0.01),
        P(pel + la, L["hipw"] + 0.02), P(pel + ra, -L["hipw"] - 0.02),
    ]
    frames.append(f)

J = {n: i for i, n in enumerate(JOINTS)}
fi = lambda t: int(round(t * FPS))
pelvis_y = lambda f: (frames[f][J["l_hip"]][1] + frames[f][J["r_hip"]][1]) / 2
stand = pelvis_y(0)
peak_f = max(range(len(frames)), key=pelvis_y)
cf = fi(T_CONTACT)
hand = frames[cf][J["r_wrist"]]
contact_pt = [hand[0] + 0.04, hand[1] + 0.12, hand[2]]

# bal: pass van spelverdeler -> contact -> smash naar overkant
ball = []
for t in times:
    if t < 0.55:
        ball.append(None); continue
    if t <= T_CONTACT:
        s = (t - 0.55) / (T_CONTACT - 0.55)
        a = [-0.6, 2.3, 3.2]
        x = a[0] + (contact_pt[0] - a[0]) * s
        z = a[2] + (contact_pt[2] - a[2]) * s
        y = a[1] + (contact_pt[1] - a[1]) * s + 4 * 1.6 * s * (1 - s)
    else:
        s = min(1.0, (t - T_CONTACT) / 0.32)
        b = [6.2, 0.11, -1.4]
        x = contact_pt[0] + (b[0] - contact_pt[0]) * s
        z = contact_pt[2] + (b[2] - contact_pt[2]) * s
        y = contact_pt[1] + (b[1] - contact_pt[1]) * s - 0.6 * s * (1 - s)
        if t > T_CONTACT + 0.32:
            d = t - T_CONTACT - 0.32
            x, y, z = b[0] + 4 * d, 0.11 + abs(math.sin(d * 7)) * 0.6 * math.exp(-d * 3), b[2] - d
    ball.append([round(x, 3), round(y, 3), round(z, 3)])

def knee_angle(f, side):
    h, k, a = (np.array(frames[f][J[f"{side}_{n}"]]) for n in ("hip", "knee", "ankle"))
    u, w = h - k, a - k
    return math.degrees(math.acos(np.dot(u, w) / np.linalg.norm(u) / np.linalg.norm(w)))

lf = fi(T_LAND)
land_knee = min(min(knee_angle(f, "l"), knee_angle(f, "r")) for f in range(lf, min(lf + 10, len(frames))))
pen_knee = min(knee_angle(fi(1.0), s) for s in "lr")
appr = (pelvis_y and (frames[fi(1.2)][J["l_hip"]][0] - frames[fi(0.35)][J["l_hip"]][0]) / (1.2 - 0.35))
balls = [b for b in ball]
ball_speed = math.dist(ball[cf + 4], ball[cf + 1]) / (3 / FPS) * 3.6

data = {
    "meta": {"title": "Smash · rechtshandige aanvaller", "fps": FPS, "source": "Gesimuleerde demo-data",
             "net_height": 2.43, "athlete": "Aanvaller #7"},
    "joints": JOINTS,
    "bones": [["l_shoulder", "r_shoulder"], ["l_hip", "r_hip"], ["l_shoulder", "l_hip"], ["r_shoulder", "r_hip"],
              ["l_shoulder", "l_elbow"], ["l_elbow", "l_wrist"], ["r_shoulder", "r_elbow"], ["r_elbow", "r_wrist"],
              ["l_hip", "l_knee"], ["l_knee", "l_ankle"], ["r_hip", "r_knee"], ["r_knee", "r_ankle"],
              ["nose", "l_eye"], ["nose", "r_eye"], ["l_eye", "l_ear"], ["r_eye", "r_ear"]],
    "frames": frames,
    "ball": ball,
    "events": [
        {"name": "Aanloop", "t": 0.35}, {"name": "Remstap", "t": 1.0}, {"name": "Afsprong", "t": T_OFF},
        {"name": "Balcontact", "t": T_CONTACT}, {"name": "Landing", "t": T_LAND},
    ],
    "metrics": {
        "jump_height": round(pelvis_y(peak_f) - pelvis_y(fi(1.2)) , 2),
        "contact_height": round(contact_pt[1], 2),
        "approach_speed": round(appr, 2),
        "flight_time": round(T_LAND - T_OFF, 2),
        "penultimate_knee": round(pen_knee),
        "landing_knee": round(land_knee),
        "ball_speed": round(ball_speed),
        "contact_to_net": round(-contact_pt[0], 2),
    },
}
json.dump(data, open(sys.argv[1] if len(sys.argv) > 1 else "smash3d.json", "w"), separators=(",", ":"))
print(len(frames), "frames", data["metrics"], "stand", round(stand, 2), "peak", round(pelvis_y(peak_f), 2))
