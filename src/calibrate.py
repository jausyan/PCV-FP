"""Stereo calibration from images captured by capture.py.

Writes stereo_params.npz (K1,D1,K2,D2,R,T,R1,R2,P1,P2,Q,image_size).
Units follow SQUARE_SIZE (mm), so Q/T/depth come out in mm.
"""
import glob
import sys

import cv2
import numpy as np

import config

CB = config.CHECKERBOARD
CRIT = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)


def main():
    objp = np.zeros((CB[0] * CB[1], 3), np.float32)
    objp[:, :2] = np.mgrid[0:CB[0], 0:CB[1]].T.reshape(-1, 2)
    objp *= config.SQUARE_SIZE

    lefts = sorted(glob.glob(config.LEFT_IMG_GLOB))
    rights = sorted(glob.glob(config.RIGHT_IMG_GLOB))
    if not lefts or len(lefts) != len(rights):
        sys.exit(f"Need matching image pairs (left={len(lefts)}, right={len(rights)})")

    objpoints, pts_l, pts_r, size = [], [], [], None
    for lf, rf in zip(lefts, rights):
        gl = cv2.cvtColor(cv2.imread(lf), cv2.COLOR_BGR2GRAY)
        gr = cv2.cvtColor(cv2.imread(rf), cv2.COLOR_BGR2GRAY)
        size = gl.shape[::-1]
        ok_l, cl = cv2.findChessboardCorners(gl, CB, None)
        ok_r, cr = cv2.findChessboardCorners(gr, CB, None)
        if not (ok_l and ok_r):
            print("Skipped (no board):", lf)
            continue
        pts_l.append(cv2.cornerSubPix(gl, cl, (11, 11), (-1, -1), CRIT))
        pts_r.append(cv2.cornerSubPix(gr, cr, (11, 11), (-1, -1), CRIT))
        objpoints.append(objp)
        print("Detected:", lf)

    print("Valid pairs:", len(objpoints))
    if len(objpoints) < 10:
        sys.exit("Not enough valid pairs (need >= 10)")

    rms_l, K1, D1, _, _ = cv2.calibrateCamera(objpoints, pts_l, size, None, None)
    rms_r, K2, D2, _, _ = cv2.calibrateCamera(objpoints, pts_r, size, None, None)
    print(f"Left RMS: {rms_l:.3f}  Right RMS: {rms_r:.3f}")

    rms, K1, D1, K2, D2, R, T, _, _ = cv2.stereoCalibrate(
        objpoints, pts_l, pts_r, K1, D1, K2, D2, size,
        criteria=(cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-5),
        flags=cv2.CALIB_FIX_INTRINSIC)
    print(f"Stereo RMS: {rms:.3f} (good: < 1.0)")
    print(f"Baseline: {np.linalg.norm(T):.1f} mm")

    R1, R2, P1, P2, Q, _, _ = cv2.stereoRectify(K1, D1, K2, D2, size, R, T, alpha=0)

    np.savez(config.STEREO_PARAMS, K1=K1, D1=D1, K2=K2, D2=D2, R=R, T=T,
             R1=R1, R2=R2, P1=P1, P2=P2, Q=Q, image_size=size)
    print("Saved", config.STEREO_PARAMS)


if __name__ == "__main__":
    main()
