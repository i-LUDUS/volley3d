"""Stap 1: frames uit de video, 2D-pose (Ultralytics YOLO-pose) en bal (kleurdetectie)."""
import glob
import json
import os
import subprocess

import cv2
import numpy as np


def video_info(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                          "stream=width,height,r_frame_rate", "-of", "json", path],
                         capture_output=True, text=True, check=True).stdout
    s = json.loads(out)["streams"][0]
    num, den = s["r_frame_rate"].split("/")
    return int(s["width"]), int(s["height"]), float(num) / float(den)


def extract_frames(video, out_dir, step=1, width=1920):
    os.makedirs(out_dir, exist_ok=True)
    if not glob.glob(os.path.join(out_dir, "*.jpg")):
        vf = f"select=not(mod(n\\,{step})),scale={width}:-2" if step > 1 else f"scale={width}:-2"
        subprocess.run(["ffmpeg", "-v", "error", "-i", video, "-vf", vf, "-vsync", "0", "-q:v", "3",
                        os.path.join(out_dir, "%05d.jpg")], check=True)
    return sorted(glob.glob(os.path.join(out_dir, "*.jpg")))


def detect_pose(frames, model="yolo11m-pose.pt", imgsz=1280, progress=print):
    """Keypoints (N,17,3) = u, v, betrouwbaarheid van de gevolgde aanvaller (NaN als niet gevonden)."""
    from ultralytics import YOLO
    m = YOLO(model)
    out = np.full((len(frames), 17, 3), np.nan)
    prev = None
    for i, f in enumerate(frames):
        r = m.predict(f, imgsz=imgsz, conf=0.25, verbose=False)[0]
        if r.keypoints is None or not len(r.boxes):
            continue
        boxes = r.boxes.xyxy.cpu().numpy()
        c = (boxes[:, :2] + boxes[:, 2:]) / 2
        area = np.prod(boxes[:, 2:] - boxes[:, :2], 1)
        k = int(np.argmax(area)) if prev is None else int(np.argmin(np.linalg.norm(c - prev, axis=1)))
        prev = c[k]
        out[i, :, :2] = r.keypoints.xy.cpu().numpy()[k]
        out[i, :, 2] = r.keypoints.conf.cpu().numpy()[k]
        if progress and i % 25 == 0:
            progress(f"  pose {i + 1}/{len(frames)}")
    return out


def detect_ball(frames, kp, hsv_lo=(14, 150, 110), hsv_hi=(32, 255, 255), floor_y=None):
    """Gele bal via kleur. Gezicht van de speler wordt gemaskeerd; vloer onder floor_y genegeerd."""
    out, prev = [], None
    for i, f in enumerate(frames):
        im = cv2.imread(f)
        h = im.shape[0]
        mask = cv2.inRange(cv2.cvtColor(im, cv2.COLOR_BGR2HSV), hsv_lo, hsv_hi)
        mask[int(floor_y if floor_y else h * 0.74):] = 0
        for j in range(5):
            if not np.isnan(kp[i, j, 0]) and kp[i, j, 2] > 0.3:
                cv2.circle(mask, (int(kp[i, j, 0]), int(kp[i, j, 1])), int(h * 0.05), 0, -1)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        n, _, st, cen = cv2.connectedComponentsWithStats(mask)
        best = None
        for k in range(1, n):
            x, y, w, hh, a = st[k]
            if a < 25 or a > 9000 or not (0.45 < w / hh < 2.2) or a / (w * hh) < 0.4:
                continue
            d = 0 if prev is None else np.hypot(*(cen[k] - prev[0])) / max(1, i - prev[1])
            if prev is not None and i - prev[1] < 6 and d > 140:
                continue
            score = a - 2 * d
            if best is None or score > best[0]:
                best = (score, cen[k], a)
        if best:
            prev = (best[1], i)
            out.append([round(float(best[1][0]), 1), round(float(best[1][1]), 1), int(best[2])])
        else:
            out.append(None)
    return out
