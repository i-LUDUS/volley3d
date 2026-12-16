"""Zet pose2d.npy + ball2d.json van een pipeline-run om naar JSON voor tests/parity.mjs.

  python tests/export_parity.py out/ > /tmp/in.json
"""
import json
import os
import sys

import numpy as np

out = sys.argv[1]
kp = np.load(os.path.join(out, "pose2d.npy"))
balls = json.load(open(os.path.join(out, "ball2d.json")))
json.dump({"kp": [[[None if np.isnan(v) else float(v) for v in p] for p in f] for f in kp], "balls": balls}, sys.stdout)
