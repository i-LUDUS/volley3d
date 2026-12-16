"""Zet de viewer-app (viewer/index.html + volley3d.js) naast de data, en bouwt een site-map voor GitHub Pages.

volley3d.js is de browserversie van de pipeline ("Eigen video analyseren"); de ONNX-modellen staan in
docs/models/ en worden, als ze naast de viewer ontbreken, van de Pages-site geladen.
"""
import json
import os
import shutil

VIEWER = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "viewer", "index.html")
VIEWER_JS = os.path.join(os.path.dirname(VIEWER), "volley3d.js")


def _viewer_path():
    if not os.path.exists(VIEWER):
        raise FileNotFoundError(f"Viewer niet gevonden op {VIEWER}. Installeer het pakket met 'pip install -e .' vanuit de repo.")
    return VIEWER


def _copy_viewer(dest):
    shutil.copyfile(_viewer_path(), os.path.join(dest, "index.html"))
    shutil.copyfile(VIEWER_JS, os.path.join(dest, "volley3d.js"))


def build(out_dir):
    """Kopieert de viewer naar out_dir; die leest smash3d.json en footage.mp4 uit dezelfde map."""
    _copy_viewer(out_dir)


def site(out_dir, site_dir, name):
    """Zet een verwerkte clip in een site-map (bv. docs/ voor GitHub Pages) onder clips/<name>/."""
    dest = os.path.join(site_dir, "clips", name)
    os.makedirs(dest, exist_ok=True)
    for f in ("smash3d.json", "footage.mp4"):
        src = os.path.join(out_dir, f)
        if os.path.exists(src):
            shutil.copyfile(src, os.path.join(dest, f))
    _copy_viewer(site_dir)
    index = os.path.join(site_dir, "clips", "index.json")
    clips = json.load(open(index)) if os.path.exists(index) else []
    clips = [c for c in clips if c["name"] != name] + [{"name": name, "data": f"clips/{name}/smash3d.json",
                                                         "video": f"clips/{name}/footage.mp4"}]
    json.dump(clips, open(index, "w"), indent=2)
    return f"index.html?data=clips/{name}/smash3d.json&video=clips/{name}/footage.mp4"
