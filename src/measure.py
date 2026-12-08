"""Measure person height and held-object size (cm) from a stereo video.

Pipeline: rectify -> SGBM disparity -> depth Z = f*B/d -> segment ROI by
depth -> pixel bbox -> real size = pixel size * Z / f.

First frame opens twice: select the PERSON box, then the OBJECT box
(ENTER to confirm). Keys during playback: p = re-select person,
o = re-select object, q = quit.

Outputs measurements.csv (per frame) and prints the median summary,
the values to compare with manual measurements (see evaluate.py).
"""
import argparse
import csv

import cv2
import numpy as np

import config
from stereo_utils import Stereo, open_videos

PERSON_BAND = 350.0  # mm: keep pixels within this depth of the ROI median
OBJECT_BAND = 120.0
MIN_PIXELS = 300


def segment(z, roi, band):
    """Depth-based mask of the main object inside roi. Returns (mask, Zmed) or None."""
    x, y, w, h = roi
    sub = z[y:y + h, x:x + w]
    valid = np.isfinite(sub) & (sub > 200) & (sub < 10000)
    if valid.sum() < MIN_PIXELS:
        return None
    zmed = float(np.median(sub[valid]))
    mask = (valid & (np.abs(sub - zmed) < band)).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    mask &= valid.astype(np.uint8)  # closing may add pixels without depth
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask)
    if n < 2:
        return None
    k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    if stats[k, cv2.CC_STAT_AREA] < MIN_PIXELS:
        return None
    full = np.zeros(z.shape, bool)
    full[y:y + h, x:x + w] = lab == k
    return full, zmed


def measure(z, roi, band, f):
    """Return dict(distance, width, height, length) in cm, plus bbox, or None."""
    seg = segment(z, roi, band)
    if seg is None:
        return None
    mask, _ = seg
    ys, xs = np.nonzero(mask)
    x0, x1 = np.percentile(xs, [1, 99])
    y0, y1 = np.percentile(ys, [1, 99])
    zs = z[mask]
    zd = float(np.median(zs))
    z_lo, z_hi = np.percentile(zs, [5, 95])
    return {
        "distance": zd / 10,
        "width": (x1 - x0) * zd / f / 10,    # px -> mm -> cm
        "height": (y1 - y0) * zd / f / 10,
        "length": float(z_hi - z_lo) / 10,    # visible depth extent
        "bbox": (int(x0), int(y0), int(x1 - x0), int(y1 - y0)),
    }


def pick(win, frame, label):
    print(f"Select {label} box, then ENTER")
    r = cv2.selectROI(win, frame, False, False)
    return r if r[2] and r[3] else None


def label(img, m, name, color):
    x, y, w, h = m["bbox"]
    cv2.rectangle(img, (x, y), (x + w, y + h), color, 2)
    lines = [f"{name} dist {m['distance']:.0f}cm", f"H {m['height']:.1f}cm  W {m['width']:.1f}cm"]
    if name == "Object":
        lines.append(f"L(depth) {m['length']:.1f}cm")
    for i, t in enumerate(reversed(lines)):
        cv2.putText(img, t, (x, max(y - 8 - 22 * i, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--left", default=config.LEFT_VIDEO)
    ap.add_argument("--right", default=config.RIGHT_VIDEO)
    ap.add_argument("--person-roi", help="x,y,w,h (skip interactive select)")
    ap.add_argument("--object-roi", help="x,y,w,h")
    ap.add_argument("--skip", type=int, default=0, help="process every N+1th frame")
    ap.add_argument("--no-gui", action="store_true")
    ap.add_argument("--out", default=str(config.ROOT / "measurements.csv"))
    ap.add_argument("--video-out", help="write annotated video here")
    a = ap.parse_args()

    st = Stereo()
    lv, rv = open_videos(a.left, a.right)
    parse = lambda s: tuple(int(v) for v in s.split(",")) if s else None
    p_roi, o_roi = parse(a.person_roi), parse(a.object_roi)
    print(f"f={st.f:.1f}px  baseline={st.baseline:.1f}mm")

    writer = None
    rows, idx = [], -1
    while True:
        ok_l, left = lv.read()
        ok_r, right = rv.read()
        if not ok_l or not ok_r:
            break
        idx += 1
        if a.skip and idx % (a.skip + 1):
            continue

        rl, rr = st.rectify(left, right)
        if not a.no_gui and (p_roi is None or o_roi is None):
            p_roi = p_roi or pick("measure", rl, "PERSON")
            o_roi = o_roi or pick("measure", rl, "OBJECT")
        if p_roi is None or o_roi is None:
            raise SystemExit("Need person and object ROI (--person-roi/--object-roi)")

        z = st.depth_mm(st.disparity(rl, rr))
        mp = measure(z, p_roi, PERSON_BAND, st.f)
        mo = measure(z, o_roi, OBJECT_BAND, st.f)
        if mp: label(rl, mp, "Person", (0, 255, 0))
        if mo: label(rl, mo, "Object", (0, 255, 255))
        rows.append([idx] + [round(m[k], 2) if m else "" for m in (mp, mo)
                             for k in ("distance", "height", "width", "length")])

        if a.video_out:
            if writer is None:
                h, w = rl.shape[:2]
                writer = cv2.VideoWriter(a.video_out, cv2.VideoWriter_fourcc(*"mp4v"),
                                         lv.get(cv2.CAP_PROP_FPS) or 30, (w, h))
            writer.write(rl)
        if not a.no_gui:
            cv2.imshow("measure", rl)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"): break
            if key == ord("p"): p_roi = pick("measure", rl, "PERSON")
            if key == ord("o"): o_roi = pick("measure", rl, "OBJECT")

    if writer: writer.release()
    if not a.no_gui:
        cv2.destroyAllWindows()

    cols = ["frame"] + [f"{w}_{k}" for w in ("person", "object")
                        for k in ("dist", "height", "width", "length")]
    with open(a.out, "w", newline="") as fh:
        csv.writer(fh).writerows([cols] + rows)

    print(f"\nMedian over {len(rows)} frames (cm):")
    for j, c in enumerate(cols[1:], start=1):
        v = [r[j] for r in rows if r[j] != ""]
        print(f"  {c:16s} {np.median(v):7.1f}   (n={len(v)})" if v else f"  {c:16s}  n/a")
    print("Saved", a.out)


if __name__ == "__main__":
    main()
