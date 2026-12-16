"""Bouwt de interactieve viewer (index.html) uit het sjabloon."""
import json
import os

TEMPLATE = os.path.join(os.path.dirname(__file__), "viewer_template.html")


def nl(v, d=2):
    return f"{v:.{d}f}".replace(".", ",")


def build(data, report, out_html, source="Eigen opname", video_fps=None, step=1):
    s = open(TEMPLATE, encoding="utf-8").read()
    seg = report["segments"]
    fps_txt = (f"{nl(video_fps, 0)} fps, verwerkt op elk {step}e beeld: {nl(data['meta']['fps'], 1)} fps."
               if step > 1 else f"{nl(data['meta']['fps'], 1)} fps, elk beeld verwerkt.")
    rep = {
        "{{SOURCE}}": source,
        "{{FPS_TXT}}": fps_txt,
        "{{CONF}}": nl(report["pose_conf"], 2),
        "{{CAM_H}}": nl(report["camera_height"], 2),
        "{{NET_H}}": nl(data["meta"]["net_height"], 2),
        "{{BOTTOM}}": nl(report["bottom_band"], 3),
        "{{BOTTOM_EXP}}": nl(report["bottom_band_expected"], 2),
        "{{THIGH}}": nl(seg["thigh"], 2),
        "{{SHANK}}": nl(seg["shank"], 2),
        "__DATA__": json.dumps(data, separators=(",", ":")).replace("</", "<\\/"),
    }
    for k, v in rep.items():
        s = s.replace(k, v)
    with open(out_html, "w", encoding="utf-8") as f:
        f.write(s)
