"""Simple bounding-box measurer (pixels).

Detects the largest object in the frame and shows its bounding-box
width/height in pixels. If --px-per-cm is given, also shows cm.
Later, replace PX_PER_CM with real stereo depth scaling (see
ref/REPO-STEREO-CAM/distance.py).

Usage:
    python src/bbox_measure.py                      # camera 0
    python src/bbox_measure.py --camera /dev/video4
    python src/bbox_measure.py --image photo.jpg
    python src/bbox_measure.py --px-per-cm 12.5

Keys (camera mode):  s = select ROI manually, c = clear ROI, q = quit
"""
import argparse
import sys

import cv2
import numpy as np

MIN_AREA = 1500  # ignore contours smaller than this (px^2)


def find_bbox(frame, roi=None):
    """Return (x, y, w, h) of the largest object, in full-frame pixels."""
    ox, oy = 0, 0
    img = frame
    if roi is not None:
        x, y, w, h = roi
        img = frame[y:y + h, x:x + w]
        ox, oy = x, y

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (7, 7), 0)
    edges = cv2.Canny(gray, 40, 120)
    edges = cv2.morphologyEx(
        edges, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8), iterations=2
    )

    contours, _ = cv2.findContours(
        edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    contours = [c for c in contours if cv2.contourArea(c) > MIN_AREA]
    if not contours:
        return None

    x, y, w, h = cv2.boundingRect(max(contours, key=cv2.contourArea))
    return x + ox, y + oy, w, h


def draw(frame, bbox, px_per_cm):
    if bbox is None:
        cv2.putText(frame, "No object", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        return
    x, y, w, h = bbox
    cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

    lines = [f"W: {w}px  H: {h}px"]
    if px_per_cm:
        lines.append(f"W: {w / px_per_cm:.1f}cm  H: {h / px_per_cm:.1f}cm")
    for i, text in enumerate(reversed(lines)):
        cv2.putText(frame, text, (x, max(y - 8 - 24 * i, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", default="0", help="index or device path")
    ap.add_argument("--image", help="measure a still image instead")
    ap.add_argument("--px-per-cm", type=float, default=None,
                    help="optional scale; shows cm if set")
    args = ap.parse_args()

    if args.image:
        frame = cv2.imread(args.image)
        if frame is None:
            sys.exit(f"Cannot read {args.image}")
        bbox = find_bbox(frame)
        if bbox:
            print(f"bbox x={bbox[0]} y={bbox[1]} w={bbox[2]}px h={bbox[3]}px")
        draw(frame, bbox, args.px_per_cm)
        cv2.imshow("bbox", frame)
        cv2.waitKey(0)
        return

    src = int(args.camera) if args.camera.isdigit() else args.camera
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        sys.exit(f"Cannot open camera {args.camera}")

    roi = None
    while True:
        ok, frame = cap.read()
        if not ok:
            break

        draw(frame, find_bbox(frame, roi), args.px_per_cm)
        cv2.imshow("bbox", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("s"):
            r = cv2.selectROI("bbox", frame, False, False)
            roi = r if r[2] and r[3] else None
        elif key == ord("c"):
            roi = None

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
