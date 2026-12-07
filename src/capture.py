"""Capture stereo calibration pairs.

Auto mode: saves a pair when the scene has been still for STABLE_TIME s.
Keys: SPACE = save a pair now, q = quit.
"""
import time

import cv2
import numpy as np

import config

STABLE_TIME = 3.0       # seconds without motion before auto-capture
CAPTURE_INTERVAL = 5.0  # min seconds between auto-captures
MIN_MOTION_AREA = 500


def open_cam(src):
    cam = cv2.VideoCapture(src)
    cam.set(cv2.CAP_PROP_FRAME_WIDTH, config.WIDTH)
    cam.set(cv2.CAP_PROP_FRAME_HEIGHT, config.HEIGHT)
    if not cam.isOpened():
        raise RuntimeError(f"Cannot open camera {src}")
    return cam


def has_motion(frame, subtractor):
    gray = cv2.GaussianBlur(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    mask = subtractor.apply(gray)
    k = np.ones((5, 5), np.uint8)
    mask = cv2.dilate(cv2.morphologyEx(mask, cv2.MORPH_OPEN, k), k)
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return any(cv2.contourArea(c) > MIN_MOTION_AREA for c in cnts)


def main():
    config.LEFT_DIR.mkdir(parents=True, exist_ok=True)
    config.RIGHT_DIR.mkdir(parents=True, exist_ok=True)
    left_cam, right_cam = open_cam(config.LEFT_CAMERA), open_cam(config.RIGHT_CAMERA)
    bg_l = cv2.createBackgroundSubtractorMOG2(100, 40, False)
    bg_r = cv2.createBackgroundSubtractorMOG2(100, 40, False)

    count = len(list(config.LEFT_DIR.glob("*.jpg")))
    stable_start, last_capture = None, 0.0

    def save(l, r):
        nonlocal count
        name = f"{count:03d}.jpg"
        cv2.imwrite(str(config.LEFT_DIR / name), l)
        cv2.imwrite(str(config.RIGHT_DIR / name), r)
        print("Captured:", name)
        count += 1

    while True:
        left_cam.grab()
        right_cam.grab()
        ok_l, left = left_cam.retrieve()
        ok_r, right = right_cam.retrieve()
        if not ok_l or not ok_r:
            print("Camera error")
            break

        raw_l, raw_r = left.copy(), right.copy()
        moving = has_motion(left, bg_l) | has_motion(right, bg_r)
        now = time.time()

        if moving:
            stable_start = None
            status = "MOVEMENT"
        else:
            stable_start = stable_start or now
            stable = now - stable_start
            status = f"STABLE {stable:.1f}s"
            if stable >= STABLE_TIME and now - last_capture >= CAPTURE_INTERVAL:
                save(raw_l, raw_r)
                last_capture = now

        # Live checkerboard feedback
        found = cv2.findChessboardCorners(
            cv2.cvtColor(left, cv2.COLOR_BGR2GRAY), config.CHECKERBOARD,
            cv2.CALIB_CB_FAST_CHECK)[0]
        color = (0, 255, 0) if found else (0, 0, 255)
        cv2.putText(left, f"{status} | board: {'yes' if found else 'no'}",
                    (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
        cv2.putText(left, f"Captured: {count}", (30, 90),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)
        cv2.imshow("Left", left)
        cv2.imshow("Right", right)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord(" "):
            save(raw_l, raw_r)

    left_cam.release()
    right_cam.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
