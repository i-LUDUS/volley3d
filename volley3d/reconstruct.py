"""Stap 2: 2D-keypoints -> 3D in terreincoordinaten, fasen en metingen.

Model: elk keypoint ligt op een verticaal vlak evenwijdig aan de looplijn van de speler (sagittaal vlak,
verschoven met een halve lichaamsbreedte voor links/rechts). 3D = snijpunt van de camerastraal met dat vlak.
De looplijn volgt uit de voeten op de vloer; tijdens de vlucht beweegt het lichaam lineair van afzet naar landing.

Wereld (zoals de viewer verwacht): net op x=0, speler op x<0, y omhoog vanaf de vloer, z langs het net
met de antenne op |z| = 4,5 m (zijlijn).
"""
import numpy as np
from scipy.signal import savgol_filter

JOINTS = ["nose", "l_eye", "r_eye", "l_ear", "r_ear", "l_shoulder", "r_shoulder", "l_elbow", "r_elbow",
          "l_wrist", "r_wrist", "l_hip", "r_hip", "l_knee", "r_knee", "l_ankle", "r_ankle"]
SIDE = np.array([0, .03, -.03, .07, -.07, .18, -.18, .2, -.2, .2, -.2, .1, -.1, .1, -.1, .1, -.1])
PAIR = {1: 2, 2: 1, 3: 4, 4: 3, 5: 6, 6: 5, 7: 8, 8: 7, 9: 10, 10: 9, 11: 12, 12: 11, 13: 14, 14: 13, 15: 16, 16: 15}
ANKLE_H = 0.08          # hoogte van het enkel-keypoint boven de vloer
G = 9.81


def _odd(n, lo=5):
    n = max(lo, int(round(n)))
    return n if n % 2 else n + 1


def _smooth(x, win, order=2):
    win = _odd(win)
    return savgol_filter(x, win, order) if len(x) > win else x


def clean_keypoints(kp, fps):
    """Interpoleer onbetrouwbare punten, val terug op het tegenhangende punt en maak glad."""
    N = len(kp)
    core = [5, 6, 11, 12, 13, 14, 15, 16]
    conf = np.nan_to_num(kp[:, :, 2])
    full = (conf[:, core].min(1) > 0.6) & (np.nan_to_num(kp[:, core, 0], nan=0).min(1) > 25)
    if not full.any():
        raise ValueError("De speler staat in geen enkel frame volledig in beeld.")
    first = int(np.argmax(full))
    last = N - 1 - int(np.argmax(full[::-1]))
    uv = kp[:, :, :2].copy()
    uv[conf < 0.3] = np.nan
    for j, o in PAIR.items():
        m = (conf[:, j] < 0.3) & (conf[:, o] >= 0.3)
        uv[m, j] = kp[m, o, :2]
    idx = np.arange(N)
    for j in range(17):
        for c in range(2):
            s = uv[:, j, c]; ok = ~np.isnan(s)
            if ok.sum() < 2:
                continue
            uv[:, j, c] = np.interp(idx, idx[ok], s[ok])
            uv[first:last + 1, j, c] = _smooth(uv[first:last + 1, j, c], fps * 0.12)
    return uv, first, last


def reconstruct(kp, balls, cam, fps, hand="right", tail=0.5):
    uv, first, last = clean_keypoints(kp, fps)
    N = len(kp)
    idx = np.arange(N)
    sec = lambda s: max(1, int(round(s * fps)))
    WR = 10 if hand == "right" else 9

    # ---- fasen ----
    ank = np.maximum(uv[:, 15, 1], uv[:, 16, 1])
    hipv = (uv[:, 11, 1] + uv[:, 12, 1]) / 2
    peak = first + int(np.argmin(hipv[first:last + 1]))
    a0, a1 = max(first, peak - sec(0.6)), max(first + 1, peak - sec(0.4))
    b0, b1 = min(last - 1, peak + sec(0.4)), min(last, peak + sec(0.6))
    ref_pre, ref_post = np.median(ank[a0:a1]), np.median(ank[b0:b1])
    px = 0.02 * cam.H          # ~20 px op 1080p
    tko = peak
    while tko > first and ank[tko] < ref_pre - px: tko -= 1
    land = peak
    while land < last and ank[land] < ref_post - 0.75 * px: land += 1
    if land - tko < sec(0.2):
        raise ValueError("Geen sprong gevonden (vlucht korter dan 0,2 s).")

    # ---- looplijn ----
    fl = np.stack([cam.floor_pt(uv[:, j, 0], uv[:, j, 1], ANKLE_H) for j in (15, 16)], 1)
    low = ank[:, None] - uv[:, (15, 16), 1] < 1.25 * px
    cnt = low.sum(1)
    base = (fl * low[..., None]).sum(1) / np.maximum(cnt, 1)[:, None]
    base[cnt == 0] = np.nan
    base[tko + 1:land] = np.nan
    base[:first] = np.nan
    for c in (0, 2):
        s = base[:, c]; ok = ~np.isnan(s)
        s2 = np.interp(idx, idx[ok], s[ok])
        if tko - first > sec(0.4): s2[first:tko] = _smooth(s2[first:tko], fps * 0.35)
        if N - land > sec(0.35): s2[land + 1:] = _smooth(s2[land + 1:], fps * 0.25)
        base[:, c] = s2
    base[:, 1] = -cam.h
    hd = np.gradient(base[:, [0, 2]], axis=0)
    for c in range(2): hd[first:, c] = _smooth(hd[first:, c], fps * 0.7, 1)
    hd[tko:] = base[land, [0, 2]] - base[tko, [0, 2]]
    bad = np.linalg.norm(hd, axis=1) < 1e-3
    for c in range(2):
        s = hd[:, c].copy(); s[bad] = np.nan; ok = ~np.isnan(s)
        hd[:, c] = np.interp(idx, idx[ok], s[ok])
    hd /= np.linalg.norm(hd, axis=1, keepdims=True)
    left = np.stack([-hd[:, 1], np.zeros(N), hd[:, 0]], 1)

    # ---- keypoints naar 3D (camerawereld) ----
    P = np.full((N, 17, 3), np.nan)
    for i in range(first, N):
        d = cam.ray(uv[i, :, 0], uv[i, :, 1])
        n = left[i]
        Q = base[i] + SIDE[:, None] * n
        P[i] = d * ((Q @ n) / (d @ n))[:, None]

    # ---- naar terreincoordinaten ----
    nd = cam.net_dir
    perp = np.array([nd[2], 0, -nd[0]])
    if (base[tko] - cam.B) @ perp > 0: perp = -perp
    zs = 1 if np.linalg.det(np.stack([perp, [0, 1, 0], nd])) < 0 else -1   # camerawereld is gespiegeld
    ANT = cam.antenna_dist

    def W(p):
        q = p - cam.B
        return np.stack([q @ perp, p[..., 1] + cam.h, zs * (q @ nd - ANT - 4.5)], -1)
    Pw = W(P)

    # ---- bal en slagmoment ----
    con = tko + int(np.argmin(uv[tko:land, WR, 1]))
    bx = {i: b[0] for i, b in enumerate(balls) if b and i >= first}
    for i in range(tko, land):
        if all(k in bx for k in (i - 1, i, i + 1)):
            v0, v1 = bx[i] - bx[i - 1], bx[i + 1] - bx[i]
            if v0 * v1 < 0 and abs(v1 - v0) > 3:
                con = i; break
    ballw = [None] * N
    nC, QC = left[con], P[con, WR]
    for i, b in enumerate(balls):
        if not b or i < first: continue
        d = cam.ray(b[0], b[1]); t = (QC @ nC) / (d @ nC)
        if t > 0: ballw[i] = [round(float(v), 3) for v in W(d * t)]

    # ---- metingen ----
    pel = (Pw[:, 11] + Pw[:, 12]) / 2

    def kang(i, s):
        h, k, a = Pw[i, 11 + s], Pw[i, 13 + s], Pw[i, 15 + s]
        u, w = h - k, a - k
        return float(np.degrees(np.arccos(np.clip(u @ w / np.linalg.norm(u) / np.linalg.norm(w), -1, 1))))
    pk = tko + int(np.argmax(pel[tko:land, 1]))
    stance = [(kang(i, s), i) for i in range(max(first, tko - sec(0.5)), tko + 1) for s in (0, 1) if low[i, s]]
    pen_k, pen = min(stance) if stance else (None, max(first, tko - sec(0.15)))
    lnd = [kang(i, s) for i in range(land, min(N, land + sec(0.4))) for s in (0, 1) if low[i, s]]
    handp = Pw[con, WR]
    look = sec(0.4)
    appr = np.linalg.norm(base[tko, [0, 2]] - base[max(first, tko - look), [0, 2]]) / (min(look, tko - first) / fps)
    flight = (land - tko) / fps
    M = {
        "jump_height": round(G * flight ** 2 / 8, 2),
        "pelvis_rise": round(float(pel[pk, 1] - pel[tko, 1]), 2),
        "contact_height": round(float(handp[1] + 0.1), 2),
        "approach_speed": round(float(appr), 2),
        "flight_time": round(flight, 2),
        "landing_knee": int(round(min(lnd))) if lnd else None,
        "contact_to_net": round(float(-handp[0]), 2),
        "broad_jump": round(float(np.linalg.norm(base[land, [0, 2]] - base[tko, [0, 2]])), 2),
    }
    if pen_k is not None: M["penultimate_knee"] = int(round(pen_k))
    after = [i for i in range(con + 1, con + sec(0.13)) if i < N and ballw[i]]
    if len(after) >= 2 and after[-1] > after[0]:
        M["ball_speed"] = int(round(np.linalg.norm(np.subtract(ballw[after[-1]], ballw[after[0]])) / ((after[-1] - after[0]) / fps) * 3.6))
    M = {k: v for k, v in M.items() if v is not None}

    end = min(last + 1, land + sec(tail))
    T = lambda i: round((i - first) / fps, 3)
    bones = {'thigh': (11, 13), 'shank': (13, 15), 'upper_arm': (6, 8), 'forearm': (8, 10), 'trunk': (6, 12)}
    seg = {k: round(float(np.median(np.linalg.norm(Pw[first:end, a] - Pw[first:end, b], axis=1))), 3) for k, (a, b) in bones.items()}
    fwd = cam.ray(cam.cx, cam.cy)
    data = {
        "meta": {"fps": round(fps, 3), "net_height": cam.net_h, "post_z": round(4.5 + ANT, 2), "antenna_z": 4.5,
                 "first_frame": int(first),
                 "camera": {"pos": [round(float(v), 3) for v in W(np.zeros(3))],
                            "look": [round(float(v), 3) for v in W(fwd * 6)],
                            "vfov": round(float(np.degrees(2 * np.arctan(cam.cy / cam.f))), 1)}},
        "joints": JOINTS,
        "frames": [[[round(float(c), 3) for c in p] for p in Pw[i]] for i in range(first, end)],
        "ball": ballw[first:end],
        "events": [{"name": "Remstap", "t": T(pen)}, {"name": "Afsprong", "t": T(tko)},
                   {"name": "Balcontact", "t": T(con)}, {"name": "Landing", "t": T(land)}],
        "metrics": M,
    }
    report = {"frames": [first, end], "takeoff": tko, "contact": con, "landing": land, "segments": seg,
              "camera_height": round(float(cam.h), 3), "bottom_band": round(cam.check_bottom, 3),
              "bottom_band_expected": round(cam.check_bottom_expected, 3),
              "pose_conf": round(float(np.nanmean(kp[first:end, :, 2])), 2)}
    return data, report
