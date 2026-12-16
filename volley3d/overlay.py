"""Opname met de gedetecteerde 2D-punten erover, als kleine, vlot scrubbare MP4 (elk frame een keyframe)."""
import os
import subprocess
import tempfile

import cv2

BONES = [(5, 6), (11, 12), (5, 11), (6, 12), (5, 7), (7, 9), (6, 8), (8, 10), (11, 13), (13, 15), (12, 14), (14, 16)]
RIGHT = {6, 8, 10, 12, 14, 16}


def render(frames, kp, balls, first, end, fps, out, width=960, ball_from=None):
    with tempfile.TemporaryDirectory() as tmp:
        for k, i in enumerate(range(first, end)):
            im = cv2.imread(frames[i]); a = kp[i]
            s = max(1, im.shape[1] // 400)
            for x, y in BONES:
                if a[x, 2] > .3 and a[y, 2] > .3:
                    col = (63, 210, 255) if (x in RIGHT or y in RIGHT) else (255, 255, 255)
                    cv2.line(im, (int(a[x, 0]), int(a[x, 1])), (int(a[y, 0]), int(a[y, 1])), col, s + 1, cv2.LINE_AA)
            for j in range(5, 17):
                if a[j, 2] > .3:
                    c = (int(a[j, 0]), int(a[j, 1]))
                    cv2.circle(im, c, s + 2, (80, 40, 12), -1, cv2.LINE_AA)
                    cv2.circle(im, c, s + 2, (255, 255, 255), max(1, s // 2), cv2.LINE_AA)
            b = balls[i]
            if b and (ball_from is None or i >= ball_from):
                cv2.circle(im, (int(b[0]), int(b[1])), 7 * s, (59, 116, 232), s, cv2.LINE_AA)
            h = int(im.shape[0] * width / im.shape[1]) // 2 * 2
            cv2.imwrite(os.path.join(tmp, f"{k:05d}.jpg"), cv2.resize(im, (width, h), interpolation=cv2.INTER_AREA),
                        [cv2.IMWRITE_JPEG_QUALITY, 92])
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-framerate", f"{fps:.3f}", "-i", os.path.join(tmp, "%05d.jpg"),
                        "-c:v", "libx264", "-preset", "veryfast", "-crf", "27", "-g", "1", "-pix_fmt", "yuv420p",
                        "-movflags", "+faststart", out], check=True)
