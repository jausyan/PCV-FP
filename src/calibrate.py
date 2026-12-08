"""Stereo calibration from images captured by capture.py.

Writes stereo_params.npz (K1,D1,K2,D2,R,T,R1,R2,P1,P2,Q,image_size,rect_size,fisheye).
Units follow SQUARE_SIZE (mm), so T / depth come out in mm.
MODEL = "fisheye" (T265, Kannala-Brandt) or "pinhole" (config.py).
"""
import glob
import sys

import cv2
import numpy as np

import config
from stereo_utils import rectify_fisheye

CB = config.CHECKERBOARD
CRIT = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)


def calibrate_pinhole(objpoints, pts_l, pts_r, size):
    rms_l, K1, D1, _, _ = cv2.calibrateCamera(objpoints, pts_l, size, None, None)
    rms_r, K2, D2, _, _ = cv2.calibrateCamera(objpoints, pts_r, size, None, None)
    print(f"Left RMS: {rms_l:.3f}  Right RMS: {rms_r:.3f}")
    rms, K1, D1, K2, D2, R, T, _, _ = cv2.stereoCalibrate(
        objpoints, pts_l, pts_r, K1, D1, K2, D2, size,
        criteria=(cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-5),
        flags=cv2.CALIB_FIX_INTRINSIC)
    R1, R2, P1, P2, Q, _, _ = cv2.stereoRectify(K1, D1, K2, D2, size, R, T, alpha=0)
    return rms, K1, D1, K2, D2, R, T, R1, R2, P1, P2, Q, size


def _fisheye_single(op, pts, size, flags, crit):
    f0 = 285.0  # T265 fisheye focal length is about 285 px
    K = np.array([[f0, 0, size[0] / 2], [0, f0, size[1] / 2], [0, 0, 1.0]])
    D = np.zeros((4, 1))
    return cv2.fisheye.calibrate(op, pts, size, K, D, flags=flags, criteria=crit)


def _per_image_error(op, pts, K, D, rvecs, tvecs):
    errs = []
    for o, p, rv, tv in zip(op, pts, rvecs, tvecs):
        proj, _ = cv2.fisheye.projectPoints(o, rv, tv, K, D)
        errs.append(float(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - p.reshape(-1, 2)) ** 2, axis=1)))))
    return np.array(errs)


def calibrate_fisheye(objpoints, pts_l, pts_r, size, rect_size):
    """objpoints: list of (N,3); pts_*: list of (N,1,2). Fisheye (equidistant) model.

    Robust: starts from an intrinsic guess, skips ill-conditioned pairs, then drops
    pairs whose reprojection error is an outlier before the stereo step.
    """
    F = cv2.fisheye
    op = [o.reshape(1, -1, 3).astype(np.float64) for o in objpoints]
    pl = [p.reshape(-1, 1, 2).astype(np.float64) for p in pts_l]
    pr = [p.reshape(-1, 1, 2).astype(np.float64) for p in pts_r]
    flags = F.CALIB_RECOMPUTE_EXTRINSIC | F.CALIB_FIX_SKEW | F.CALIB_USE_INTRINSIC_GUESS
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-6)

    # 1) keep only pairs the solver accepts (both cameras), added one by one
    keep = []
    for i in range(len(op)):
        idx = keep + [i]
        try:
            for pts in (pl, pr):
                _fisheye_single([op[j] for j in idx], [pts[j] for j in idx], size, flags, crit)
            keep = idx
        except cv2.error:
            print(f"  dropped pair #{i} (ill-conditioned)")

    # 2) iteratively drop reprojection-error outliers
    for _ in range(4):
        res = []
        for pts in (pl, pr):
            o = [op[j] for j in keep]
            p = [pts[j] for j in keep]
            rms, K, D, rv, tv = _fisheye_single(o, p, size, flags, crit)
            res.append((rms, K, D, _per_image_error(o, p, K, D, rv, tv)))
        err = np.maximum(res[0][3], res[1][3])
        limit = max(2.0 * np.median(err), 1.0)
        bad = [k for k, e in enumerate(err) if e > limit]
        if not bad or len(keep) - len(bad) < 10:
            break
        for k in sorted(bad, reverse=True):
            print(f"  dropped pair #{keep[k]} (reproj error {err[k]:.2f}px)")
            del keep[k]

    (rms_l, K1, D1, _), (rms_r, K2, D2, _) = res
    print(f"Pairs used: {len(keep)}   Left RMS: {rms_l:.3f}  Right RMS: {rms_r:.3f}")

    # Stereo extrinsics: undistort corners with each fisheye model into normalised
    # (x/z, y/z) coordinates, then solve R,T with the ordinary stereoCalibrate.
    # (cv2.fisheye.stereoCalibrate is brittle on real data.) Intrinsics stay fixed.
    I3, Z4 = np.eye(3), np.zeros((4, 1))
    obj = [objpoints[j].astype(np.float32) for j in keep]
    nl = [F.undistortPoints(pl[j], K1, D1).reshape(-1, 1, 2).astype(np.float32) for j in keep]
    nr = [F.undistortPoints(pr[j], K2, D2).reshape(-1, 1, 2).astype(np.float32) for j in keep]
    rms_n, _, _, _, _, R, T, _, _ = cv2.stereoCalibrate(
        obj, nl, nr, I3, Z4, I3, Z4, size, flags=cv2.CALIB_FIX_INTRINSIC,
        criteria=(cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 200, 1e-9))
    rms = rms_n * 0.5 * (K1[0, 0] + K2[0, 0])  # normalised -> approx. pixels
    R1, R2, P1, P2, Q = rectify_fisheye(K1, D1, K2, D2, R, T, size, rect_size)
    return rms, K1, D1, K2, D2, R, T, R1, R2, P1, P2, Q, rect_size


def find_pairs():
    objp = np.zeros((CB[0] * CB[1], 3), np.float32)
    objp[:, :2] = np.mgrid[0:CB[0], 0:CB[1]].T.reshape(-1, 2)
    objp *= config.SQUARE_SIZE

    lefts = sorted(glob.glob(config.LEFT_IMG_GLOB))
    rights = sorted(glob.glob(config.RIGHT_IMG_GLOB))
    if not lefts or len(lefts) != len(rights):
        sys.exit(f"Need matching image pairs (left={len(lefts)}, right={len(rights)})")

    objpoints, pts_l, pts_r, size = [], [], [], None
    keys = []
    for lf, rf in zip(lefts, rights):
        gl = cv2.cvtColor(cv2.imread(lf), cv2.COLOR_BGR2GRAY)
        gr = cv2.cvtColor(cv2.imread(rf), cv2.COLOR_BGR2GRAY)
        size = gl.shape[::-1]
        ok_l, cl = cv2.findChessboardCorners(gl, CB, None)
        ok_r, cr = cv2.findChessboardCorners(gr, CB, None)
        if not (ok_l and ok_r):
            print("Skipped (no board):", lf)
            continue
        cl = cv2.cornerSubPix(gl, cl, (11, 11), (-1, -1), CRIT)
        cr = cv2.cornerSubPix(gr, cr, (11, 11), (-1, -1), CRIT)
        # The board is symmetric under 180 deg, so OpenCV may number its corners from
        # opposite ends in the two images. Make the order agree (first->last direction).
        if np.dot((cl[-1] - cl[0]).ravel(), (cr[-1] - cr[0]).ravel()) < 0:
            cr = cr[::-1].copy()
        # skip near-duplicate poses (same board centre and size as one already kept)
        key = np.array([*cl.reshape(-1, 2).mean(0), np.ptp(cl.reshape(-1, 2)[:, 0])])
        if any(np.hypot(*(key[:2] - k[:2])) < 10 and abs(key[2] - k[2]) / k[2] < 0.05 for k in keys):
            print("Skipped (duplicate pose):", lf)
            continue
        keys.append(key)
        pts_l.append(cl)
        pts_r.append(cr)
        objpoints.append(objp)
        print("Detected:", lf)
    return objpoints, pts_l, pts_r, size


def main():
    objpoints, pts_l, pts_r, size = find_pairs()
    print("Valid pairs:", len(objpoints))
    if len(objpoints) < 10:
        sys.exit("Not enough valid pairs (need >= 10)")

    fisheye = config.MODEL == "fisheye"
    if fisheye:
        res = calibrate_fisheye(objpoints, pts_l, pts_r, size, config.RECT_SIZE)
    else:
        res = calibrate_pinhole(objpoints, pts_l, pts_r, size)
    rms, K1, D1, K2, D2, R, T, R1, R2, P1, P2, Q, rect_size = res

    print(f"Stereo RMS: {rms:.3f} (good: < 1.0)")
    print(f"Baseline: {np.linalg.norm(T):.1f} mm  (T265 spec: ~64 mm)")

    np.savez(config.STEREO_PARAMS, K1=K1, D1=D1, K2=K2, D2=D2, R=R, T=T,
             R1=R1, R2=R2, P1=P1, P2=P2, Q=Q, image_size=size,
             rect_size=rect_size, fisheye=fisheye)
    print("Saved", config.STEREO_PARAMS)


if __name__ == "__main__":
    main()
