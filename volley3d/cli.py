"""Commandoregel.

  volley3d run clip.mp4 --calib calib.json --out out/      volledige pipeline -> out/index.html
  volley3d calib-frame clip.mp4 --out calib.jpg            eerste frame met pixelraster, om de kalibratie af te lezen
  volley3d site out/ docs/ --name smash-01                 verwerkte clip in een site-map zetten (GitHub Pages)
"""
import argparse
import json
import os
import sys

import numpy as np


def cmd_run(a):
    from . import camera, detect, overlay, reconstruct, viewer
    os.makedirs(a.out, exist_ok=True)
    W0, H0, vfps = detect.video_info(a.video)
    step = a.step or max(1, int(round(vfps / 60)))
    fps = vfps / step
    print(f"video {W0}x{H0} @ {vfps:.1f} fps -> elk {step}e beeld ({fps:.1f} fps)")
    frames = detect.extract_frames(a.video, os.path.join(a.out, "frames"), step, a.width)
    H = int(round(H0 * a.width / W0 / 2) * 2)
    kp_path, ball_path = os.path.join(a.out, "pose2d.npy"), os.path.join(a.out, "ball2d.json")
    if os.path.exists(kp_path) and not a.redo:
        kp = np.load(kp_path); print("pose uit cache")
    else:
        print(f"pose ({len(frames)} frames, {a.model}) ...")
        kp = detect.detect_pose(frames, a.model, a.imgsz); np.save(kp_path, kp)
    if os.path.exists(ball_path) and not a.redo:
        balls = json.load(open(ball_path))
    else:
        balls = detect.detect_ball(frames, kp); json.dump(balls, open(ball_path, "w"))
    cam = camera.Camera.from_file(a.calib, a.width, H)
    print(f"camera: hoogte {cam.h:.2f} m, kanteling {np.degrees(cam.pitch):.1f} graden, "
          f"onderrand net {cam.check_bottom:.3f} m (verwacht {cam.check_bottom_expected:.2f})")
    if abs(cam.check_bottom - cam.check_bottom_expected) > 0.08:
        print("  LET OP: de kalibratie lijkt niet te kloppen (onderrand wijkt > 8 cm af). Controleer de punten of de beeldhoek.")
    data, rep = reconstruct.reconstruct(kp, balls, cam, fps, a.hand)
    data["meta"].update({"title": a.title, "source": a.source, "video_fps": vfps,
                         "report": {**rep, "step": step, "video_fps": round(vfps, 3)}})
    json.dump(data, open(os.path.join(a.out, "smash3d.json"), "w"), separators=(",", ":"))
    first, end = rep["frames"]
    ball_from = max(first, rep["takeoff"] - int(fps * 0.3))
    overlay.render(frames, kp, balls, first, end, fps, os.path.join(a.out, "footage.mp4"), ball_from=ball_from)
    viewer.build(a.out)
    print("metingen:", json.dumps(data["metrics"], ensure_ascii=False))
    print("botlengtes (m):", rep["segments"])
    print(f"klaar: {a.out}/ (open met: cd {a.out} && python -m http.server 8000)")


def cmd_calib_frame(a):
    import subprocess, cv2
    from .detect import video_info
    W0, H0, _ = video_info(a.video)
    tmp = a.out + ".raw.jpg"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", str(a.t), "-i", a.video, "-frames:v", "1",
                    "-vf", f"scale={a.width}:-2", tmp], check=True)
    im = cv2.imread(tmp); os.remove(tmp)
    h, w = im.shape[:2]
    for x in range(0, w, 50):
        cv2.line(im, (x, 0), (x, h), (0, 0, 255) if x % 250 == 0 else (90, 90, 90), 1)
        if x % 250 == 0: cv2.putText(im, str(x), (x + 3, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
    for y in range(0, h, 50):
        cv2.line(im, (0, y), (w, y), (0, 0, 255) if y % 250 == 0 else (90, 90, 90), 1)
        if y % 250 == 0: cv2.putText(im, str(y), (3, y - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
    cv2.imwrite(a.out, im)
    print(f"{a.out} geschreven ({w}x{h}). Vul deze maat in als image_size in calib.json.")


def cmd_site(a):
    from . import viewer
    url = viewer.site(a.out, a.site, a.name)
    print(f"clip '{a.name}' staat in {a.site}/clips/{a.name}/")
    print(f"open: {url}")


def main(argv=None):
    p = argparse.ArgumentParser(prog="volley3d", description="Volleybalclip -> 3D-skelet en interactieve viewer")
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="volledige pipeline")
    r.add_argument("video"); r.add_argument("--calib", required=True); r.add_argument("--out", default="out")
    r.add_argument("--step", type=int, help="elk n-de beeld (standaard: zo dicht mogelijk bij 60 fps)")
    r.add_argument("--width", type=int, default=1920, help="verwerkingsbreedte in px")
    r.add_argument("--model", default="yolo11m-pose.pt"); r.add_argument("--imgsz", type=int, default=1280)
    r.add_argument("--hand", choices=["right", "left"], default="right", help="slaghand")
    r.add_argument("--title", default="Smash"); r.add_argument("--source", default="Eigen opname")
    r.add_argument("--redo", action="store_true", help="detectie opnieuw, cache negeren")
    r.set_defaults(fn=cmd_run)
    c = sub.add_parser("calib-frame", help="frame met pixelraster voor de kalibratie")
    c.add_argument("video"); c.add_argument("--out", default="calib.jpg")
    c.add_argument("--t", type=float, default=0.0); c.add_argument("--width", type=int, default=1920)
    c.set_defaults(fn=cmd_calib_frame)
    st = sub.add_parser("site", help="verwerkte clip in een site-map zetten (bv. docs/ voor GitHub Pages)")
    st.add_argument("out", help="uitvoermap van 'run'"); st.add_argument("site", help="site-map, bv. docs")
    st.add_argument("--name", required=True, help="korte naam, wordt deel van de URL")
    st.set_defaults(fn=cmd_site)
    a = p.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
