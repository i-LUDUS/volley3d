"""Cameramodel gekalibreerd op het net.

Nodig in het kalibratiebestand (pixelcoordinaten in `image_size`):
  net_top_band     2 punten op de bovenrand van het net
  net_bottom_band  2 punten op de onderrand van het net
  post_base        voet van de netpaal (waar hij de vloer raakt)
  antenna          punt waar de antenne de netrand kruist (optioneel)
  net_height       hoogte van de netrand in m (2,43 heren, 2,24 dames)
  net_band_height  afstand boven- tot onderrand in m (meestal 1,0)
  hfov_deg         horizontale beeldhoek van de camera (GoPro Linear 16:9: ~86)
Aannames: pinhole zonder lensvervorming, geen rol; de kanteling volgt uit het verdwijnpunt van het net.
"""
import json
import numpy as np


def _line_x(p, q):
    (x1, y1), (x2, y2) = p, q
    a = (y2 - y1) / (x2 - x1)
    return a, y1 - a * x1


class Camera:
    def __init__(self, calib, width, height):
        sw, sh = width / calib["image_size"][0], height / calib["image_size"][1]
        S = lambda p: (p[0] * sw, p[1] * sh)
        self.W, self.H = width, height
        self.cx, self.cy = width / 2, height / 2
        self.f = (width / 2) / np.tan(np.radians(calib.get("hfov_deg", 85.8)) / 2)
        self.net_h = calib.get("net_height", 2.43)
        band_h = calib.get("net_band_height", 1.0)
        a1, b1 = _line_x(*[S(p) for p in calib["net_top_band"]])
        a2, b2 = _line_x(*[S(p) for p in calib["net_bottom_band"]])
        vx = (b2 - b1) / (a1 - a2); self.vp = (vx, a1 * vx + b1)
        self.pitch = np.arctan((self.cy - self.vp[1]) / self.f)
        base = S(calib["post_base"])
        top = (base[0], a1 * base[0] + b1)
        bottom = (base[0], a2 * base[0] + b2)
        # camerahoogte uit paal + nethoogte
        d1, d2 = self.ray(*base), self.ray(*top)
        B1 = d1 * (-1 / d1[1]); r = np.hypot(B1[0], B1[2])
        T1 = d2 * (r / np.hypot(d2[0], d2[2]))
        self.h = self.net_h / (T1[1] - B1[1])
        self.B = d1 * (-self.h / d1[1])
        dv = self.ray(*self.vp)
        nd = -np.array([dv[0], 0, dv[2]]); self.net_dir = nd / np.linalg.norm(nd)
        # controle: onderrand
        d3 = self.ray(*bottom); P3 = d3 * (np.hypot(self.B[0], self.B[2]) / np.hypot(d3[0], d3[2]))
        self.check_bottom = float(P3[1] + self.h)
        self.check_bottom_expected = self.net_h - band_h
        self.antenna_dist = 0.0
        if calib.get("antenna"):
            da = self.ray(*S(calib["antenna"]))
            M = np.array([da[[0, 2]], -self.net_dir[[0, 2]]]).T
            self.antenna_dist = float(np.linalg.solve(M, self.B[[0, 2]])[1])

    @classmethod
    def from_file(cls, path, width, height):
        return cls(json.load(open(path)), width, height)

    def ray(self, u, v):
        """Richting van de camerastraal in een wereld met x rechts, y omhoog, z vooruit (camera in de oorsprong)."""
        dx, dy = (np.asarray(u, float) - self.cx) / self.f, (np.asarray(v, float) - self.cy) / self.f
        c, s = np.cos(self.pitch), np.sin(self.pitch)
        return np.stack([dx, -dy * c - s, -dy * s + c + 0 * dx], -1)

    def floor_pt(self, u, v, above=0.0):
        d = self.ray(u, v)
        return d * ((-self.h + above) / d[..., 1])[..., None]
