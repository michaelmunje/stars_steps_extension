"""Extract wall / obstacle geometry around atrium 2.100 from the GDC second-floor plan (vector PDF, page 2).

The page is converted to SVG with poppler (``pdftocairo -svg``; PyMuPDF's ``get_drawings`` silently drops about a
quarter of this file's paths, including many walls, so it is not used). Run in the project venv:
``python simplenavsim/scripts/floorplan_extract.py``.

Output ``experiments/floorplan/plan_layers.npz`` in *plan metres*: X = east, Y = north (PDF y flipped),
1 pt = 32/72 ft = 0.135467 m (scale 1/32" = 1'; the page is 17 x 11 in and MediaBox = CropBox = drawing, so there
is no page scaling; checked against the 3'-0" door swings, whose bounding boxes measure 0.91-0.92 m).

Layers (segments [N, 4] as x0, y0, x1, y1):
* ``text``  - room labels (vector-font glyphs: paths 2.05-2.25 pt tall and <= 2.3 pt wide that sit in a row with
  another glyph; decimal dots inside a label row).
* ``door``  - door symbols (a path with exactly one Bezier arc and a ~0.9 m square bounding box: arc, leaf, tick).
* ``tread`` - stair tread lines (>= 4 parallel segments of equal length, 0.6-2.2 m long, 0.2-0.4 m apart).
* ``line``  - everything else (walls, glazing, columns, stair stringers / divider, casework, single thin lines).
"""
from __future__ import annotations

import math
import re
import subprocess
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
PDF = ROOT / "experiments/GDC_floorplan.pdf"
OUT = ROOT / "experiments/floorplan/plan_layers.npz"
POPPLER = Path("/scratch/09865/mmunje/.cache/tex-env/bin/pdftocairo")
S = 32 / 72 * 0.3048                    # metres per PDF point
ROI = (280.0, 280.0, 660.0, 660.0)      # pt (x0, y0, x1, y1), y down; atrium label "2.100" at (499, 440)


def svg_paths(svg: str) -> list[np.ndarray]:
    """Every <path> as an [n, 4] segment array in page points (y down); Bezier curves as 8 chords."""
    out = []
    for m in re.finditer(r"<path ([^>]*)/>", svg):
        a = m.group(1)
        d = re.search(r' d="([^"]*)"', a).group(1)
        tr = re.search(r'transform="matrix\(([^)]*)\)"', a)
        M = np.array([float(v) for v in tr.group(1).split(",")]) if tr else np.array([1, 0, 0, 1, 0, 0.0])
        toks = re.findall(r"[MLCZ]|-?[\d.]+(?:e-?\d+)?", d)
        pts, segs, i, cur, start, ncurve = [], [], 0, None, None, 0
        while i < len(toks):
            t = toks[i]
            if t == "M":
                cur = start = (float(toks[i + 1]), float(toks[i + 2])); i += 3
            elif t == "L":
                p = (float(toks[i + 1]), float(toks[i + 2])); segs.append((*cur, *p)); cur = p; i += 3
            elif t == "C":
                P = np.array([cur] + [(float(toks[i + 1 + 2 * k]), float(toks[i + 2 + 2 * k])) for k in range(3)])
                u = np.linspace(0, 1, 9)[:, None]
                Q = (1 - u) ** 3 * P[0] + 3 * (1 - u) ** 2 * u * P[1] + 3 * (1 - u) * u ** 2 * P[2] + u ** 3 * P[3]
                segs += [(*Q[k], *Q[k + 1]) for k in range(8)]
                cur = tuple(P[3]); i += 7; ncurve += 1
            elif t == "Z":
                segs.append((*cur, *start)); cur = start; i += 1
            else:
                i += 1
        if not segs:
            continue
        s = np.array(segs, float)
        x = M[0] * s[:, [0, 2]] + M[2] * s[:, [1, 3]] + M[4]
        y = M[1] * s[:, [0, 2]] + M[3] * s[:, [1, 3]] + M[5]
        seg = np.stack([x[:, 0], y[:, 0], x[:, 1], y[:, 1]], 1)
        filled = 'fill="none"' not in a
        out.append((seg, ncurve, filled))
    return out


def main():
    with tempfile.TemporaryDirectory() as tmp:
        f = Path(tmp) / "p2.svg"
        subprocess.run([str(POPPLER), "-f", "2", "-l", "2", "-svg", str(PDF), str(f)], check=True)
        paths = svg_paths(f.read_text())
    x0, y0, x1, y1 = ROI
    paths = [p for p in paths if not p[2]]          # filled paths are only the title-block logo / lettering
    rects = np.array([[p[0][:, [0, 2]].min(), p[0][:, [1, 3]].min(), p[0][:, [0, 2]].max(), p[0][:, [1, 3]].max()]
                      for p in paths])
    keep = (rects[:, 2] > x0) & (rects[:, 0] < x1) & (rects[:, 3] > y0) & (rects[:, 1] < y1)
    paths = [p for p, k in zip(paths, keep) if k]
    rects = rects[keep]
    w, h = rects[:, 2] - rects[:, 0], rects[:, 3] - rects[:, 1]

    # text glyphs
    gi = np.flatnonzero((w <= 2.3) & (h >= 2.05) & (h <= 2.25))
    is_text = np.zeros(len(paths), bool)
    for i in gi:
        same = gi[(np.abs(rects[gi, 1] - rects[i, 1]) < 0.15) & (gi != i)]
        gap = np.minimum(np.abs(rects[same, 0] - rects[i, 2]), np.abs(rects[i, 0] - rects[same, 2]))
        is_text[i] = bool((gap < 1.6).any())
    tb = rects[is_text]
    for i in np.flatnonzero((w < 0.4) & (h < 0.4)):
        cx, cy = (rects[i, 0] + rects[i, 2]) / 2, (rects[i, 1] + rects[i, 3]) / 2
        if ((tb[:, 0] - 1.5 < cx) & (cx < tb[:, 2] + 1.5) & (tb[:, 1] - 0.3 < cy) & (cy < tb[:, 3] + 0.3)).any():
            is_text[i] = True
    # stray glyphs (e.g. '1', '4') that the row rule missed: small paths overlapping a label row
    for i in np.flatnonzero((w <= 2.3) & (h <= 2.3) & ~is_text):
        if ((tb[:, 0] - 1.6 < rects[i, 2]) & (rects[i, 0] < tb[:, 2] + 1.6)
                & (tb[:, 1] - 0.2 < rects[i, 3]) & (rects[i, 1] < tb[:, 3] + 0.2)).any():
            is_text[i] = True
    # door symbols
    ncur = np.array([p[1] for p in paths])
    door = (ncur == 1) & (np.maximum(w, h) * S > 0.6) & (np.maximum(w, h) * S < 1.1) & (np.abs(w - h) * S < 0.15)

    layers = {"text": [], "door": [], "line": []}
    for i, p in enumerate(paths):
        layers["text" if is_text[i] else "door" if door[i] else "line"].append(p[0])
    L = np.concatenate(layers["line"])
    # stair treads
    ln = np.hypot(L[:, 2] - L[:, 0], L[:, 3] - L[:, 1]) * S
    ang = np.arctan2(L[:, 3] - L[:, 1], L[:, 2] - L[:, 0]) % math.pi
    mid = (L[:, :2] + L[:, 2:]) / 2
    cand = np.flatnonzero((ln > 0.6) & (ln < 2.2))
    tread = np.zeros(len(L), bool)
    for k in cand:
        dv = np.array([math.cos(ang[k]), math.sin(ang[k])])
        nv = np.array([-dv[1], dv[0]])
        o = cand[(np.abs(((ang[cand] - ang[k] + math.pi / 2) % math.pi) - math.pi / 2) < 0.03)
                 & (np.abs(ln[cand] - ln[k]) < 0.1)]
        rel = mid[o] - mid[k]
        o = o[(np.abs(rel @ dv) * S < 0.15) & (np.abs(rel @ nv) * S < 2.0)]
        acr = np.sort(np.abs((mid[o] - mid[k]) @ nv) * S)
        acr = acr[acr > 0.05]
        tread[k] = len(acr) >= 4 and 0.2 < acr[0] < 0.4

    def to_m(a):
        a = np.asarray(a, float).reshape(-1, 4)
        return np.stack([a[:, 0] * S, -a[:, 1] * S, a[:, 2] * S, -a[:, 3] * S], 1).astype(np.float32)

    out = {"text": to_m(np.concatenate(layers["text"])), "door": to_m(np.concatenate(layers["door"])),
           "tread": to_m(L[tread]), "line": to_m(L[~tread]),
           "atrium_label": np.array([499.0 * S, -440.0 * S], np.float32),
           "roi": np.array([x0 * S, -y1 * S, x1 * S, -y0 * S], np.float32)}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez(OUT, **out)
    print({k: len(v) for k, v in out.items()})


if __name__ == "__main__":
    main()
