"""Capture stereo calibration pairs.

Auto mode: saves a pair whenever the chessboard is visible in BOTH images, the
frame is sharp and the pose is NEW (different position/size from pairs already
saved this session). No need to hold still: move the board slowly.
Magenta dots on the Left window = board centres already saved (cover the edges!).
Keys: SPACE = save a pair now, q = quit.
"""
import time

import cv2
import numpy as np

import config
from cameras import open_source

CAPTURE_INTERVAL = 0.8  # min seconds between auto-captures
MIN_SHARPNESS = 450.0   # Laplacian variance of the board area (sharp frames here: 900-1900)
MIN_MOVE_PX = 35        # a pose is "new" if the board centre moved this much ...
MIN_RESIZE = 0.12       # ... or its width/height changed by this fraction


def sharpness(gray, corners):
    x, y, w, h = cv2.boundingRect(corners.astype(np.int32))
    roi = gray[max(y, 0):y + h, max(x, 0):x + w]
    return cv2.Laplacian(roi, cv2.CV_64F).var() if roi.size else 0.0


def board_found(frame, draw=None):
    """True if the board is detected; if draw is given, paint the corners and
    the board outline on that image."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    found, corners = cv2.findChessboardCorners(
        gray, config.CHECKERBOARD,
        cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE)
    if draw is not None and found:
        cv2.drawChessboardCorners(draw, config.CHECKERBOARD, corners, found)
        x, y, w, h = cv2.boundingRect(corners.astype(np.int32))
        cv2.rectangle(draw, (x, y), (x + w, y + h), (0, 255, 0), 2)
    return found, (corners if found else None)


def pose_key(corners):
    """Rough pose descriptor of the detected board: centre, size, and tilt (corner spread)."""
    p = corners.reshape(-1, 2)
    c = p.mean(0)
    w, h = np.ptp(p[:, 0]), np.ptp(p[:, 1])
    return np.array([c[0], c[1], w, h])


def is_new_pose(key, saved):
    """New if it differs from every saved pose: centre moved or the board size changed enough."""
    for k in saved:
        moved = np.hypot(*(key[:2] - k[:2])) > MIN_MOVE_PX
        resized = abs(key[2] - k[2]) / k[2] > MIN_RESIZE or abs(key[3] - k[3]) / k[3] > MIN_RESIZE
        if not (moved or resized):
            return False
    return True


def main():
    config.LEFT_DIR.mkdir(parents=True, exist_ok=True)
    config.RIGHT_DIR.mkdir(parents=True, exist_ok=True)
    src = open_source()

    count = len(list(config.LEFT_DIR.glob("*.jpg")))
    last_capture = 0.0
    poses = []  # board poses saved this session (auto-capture only saves NEW poses)

    def save(l, r):
        nonlocal count
        name = f"{count:03d}.jpg"
        cv2.imwrite(str(config.LEFT_DIR / name), l)
        cv2.imwrite(str(config.RIGHT_DIR / name), r)
        print("Captured:", name)
        count += 1

    while True:
        ok, left, right = src.read()
        if not ok:
            print("Camera error")
            break

        raw_l, raw_r = left.copy(), right.copy()
        found_l, cor_l = board_found(raw_l, left)   # draws corners on the display copy
        found_r, _ = board_found(raw_r, right)
        both = found_l and found_r
        sharp = sharpness(cv2.cvtColor(raw_l, cv2.COLOR_BGR2GRAY), cor_l) if both else 0.0
        new_pose = both and is_new_pose(pose_key(cor_l), poses)
        now = time.time()

        status = "SHARP" if sharp >= MIN_SHARPNESS else "blurry - slow down"
        if new_pose and sharp >= MIN_SHARPNESS and now - last_capture >= CAPTURE_INTERVAL:
            save(raw_l, raw_r)
            poses.append(pose_key(cor_l))
            last_capture = now

        # coverage map: dots at the board centres already saved
        for k in poses:
            cv2.circle(left, (int(k[0]), int(k[1])), 6, (255, 0, 255), -1)

        color = (0, 255, 0) if both else (0, 0, 255)
        cv2.putText(left, f"{status if both else '-'} | board both: {'yes' if both else 'no'}",
                    (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
        for img, f, name in ((left, found_l, "L"), (right, found_r, "R")):
            cv2.putText(img, f"{name}: {'board OK' if f else 'no board'}",
                        (20, img.shape[0] - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                        (0, 255, 0) if f else (0, 0, 255), 2)
        hint = "NEW pose - saving" if new_pose else ("same pose, MOVE the board" if both else "")
        cv2.putText(left, hint, (20, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        cv2.putText(left, f"Captured: {count}  (this session: {len(poses)})", (20, 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)
        cv2.imshow("Left", left)
        cv2.imshow("Right", right)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord(" ") and both:
            save(raw_l, raw_r)
            poses.append(pose_key(cor_l))

    src.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
