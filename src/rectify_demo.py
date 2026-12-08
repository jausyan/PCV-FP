"""Rectification proof: same point lies on the same row in both images.

Takes one frame from the stereo videos (or --left/--right images), draws
horizontal lines across the before/after pairs, saves rectify_demo.png.
"""
import argparse

import cv2
import numpy as np

import config
from stereo_utils import Stereo, open_videos


def with_lines(l, r, step=40):
    pair = np.hstack([l, r])
    for y in range(step // 2, pair.shape[0], step):
        cv2.line(pair, (0, y), (pair.shape[1], y), (0, 255, 0), 1)
    return pair


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frame", type=int, default=30)
    ap.add_argument("--left"); ap.add_argument("--right")
    ap.add_argument("--no-gui", action="store_true")
    ap.add_argument("--out", default=str(config.ROOT / "rectify_demo.png"))
    a = ap.parse_args()

    if a.left and a.right:
        left, right = cv2.imread(a.left), cv2.imread(a.right)
    else:
        lv, rv = open_videos()
        lv.set(cv2.CAP_PROP_POS_FRAMES, a.frame); rv.set(cv2.CAP_PROP_POS_FRAMES, a.frame)
        (_, left), (_, right) = lv.read(), rv.read()

    st = Stereo()
    rl, rr = st.rectify(left, right)
    before, after = with_lines(left, right), with_lines(rl, rr)
    for img, t in ((before, "BEFORE rectification"), (after, "AFTER rectification")):
        cv2.putText(img, t, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
    after = cv2.resize(after, (before.shape[1], int(after.shape[0] * before.shape[1] / after.shape[1])))
    out = np.vstack([before, after])
    cv2.imwrite(a.out, out)
    print("Saved", a.out)
    if not a.no_gui:
        cv2.imshow("rectify", cv2.resize(out, None, fx=0.5, fy=0.5))
        cv2.waitKey(0)


if __name__ == "__main__":
    main()
