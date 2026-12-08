"""Shared stereo helpers: load calibration, rectify, disparity, depth (Z = f*B/d)."""
import cv2
import numpy as np

import config


class Stereo:
    def __init__(self, params_path=config.STEREO_PARAMS):
        d = np.load(params_path)
        self.size = tuple(int(v) for v in d["image_size"])  # (w, h) of raw frames
        self.fisheye = bool(d["fisheye"]) if "fisheye" in d else False
        out = tuple(int(v) for v in d["rect_size"]) if "rect_size" in d else self.size
        self.rect_size = out
        self.f = float(d["P1"][0, 0])          # focal length of rectified cams (px)
        self.cx = float(d["P1"][0, 2])
        self.cy = float(d["P1"][1, 2])
        self.baseline = float(np.linalg.norm(d["T"]))  # mm (square size unit)
        init = (cv2.fisheye.initUndistortRectifyMap if self.fisheye
                else cv2.initUndistortRectifyMap)
        self.map1 = init(d["K1"], d["D1"], d["R1"], d["P1"], out, cv2.CV_32FC1)
        self.map2 = init(d["K2"], d["D2"], d["R2"], d["P2"], out, cv2.CV_32FC1)
        self.matcher = cv2.StereoSGBM_create(
            minDisparity=0, numDisparities=128, blockSize=5,
            P1=8 * 5 * 5, P2=32 * 5 * 5, disp12MaxDiff=1,
            uniquenessRatio=10, speckleWindowSize=100, speckleRange=2,
            mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)

    def rectify(self, left, right):
        if (left.shape[1], left.shape[0]) != self.size:
            raise SystemExit(f"Frame size {left.shape[1]}x{left.shape[0]} != calibration "
                             f"size {self.size[0]}x{self.size[1]}; record at the calibrated size")
        l = cv2.remap(left, *self.map1, cv2.INTER_LINEAR)
        r = cv2.remap(right, *self.map2, cv2.INTER_LINEAR)
        return l, r

    def disparity(self, rect_l, rect_r):
        gl = cv2.cvtColor(rect_l, cv2.COLOR_BGR2GRAY)
        gr = cv2.cvtColor(rect_r, cv2.COLOR_BGR2GRAY)
        return self.matcher.compute(gl, gr).astype(np.float32) / 16.0

    def depth_mm(self, disp):
        """Z = f * B / d  (mm). Invalid disparity -> NaN."""
        z = np.full(disp.shape, np.nan, np.float32)
        ok = disp > 1.0
        z[ok] = self.f * self.baseline / disp[ok]
        return z


def open_videos(left_path=config.LEFT_VIDEO, right_path=config.RIGHT_VIDEO):
    l, r = cv2.VideoCapture(left_path), cv2.VideoCapture(right_path)
    if not l.isOpened() or not r.isOpened():
        raise SystemExit(f"Cannot open videos: {left_path}, {right_path}")
    return l, r


def rectify_fisheye(K1, D1, K2, D2, R, T, size, rect_size=None, focal=None):
    """Rectification for fisheye pairs. Rotations come from OpenCV; the rectified
    pinhole cameras (focal, centre, baseline) are set explicitly so the rectified
    image has a useful field of view. Returns R1, R2, P1, P2, Q."""
    rect_size = rect_size or config.RECT_SIZE
    focal = focal or config.RECT_FOCAL
    R1, R2 = cv2.fisheye.stereoRectify(
        K1, D1, K2, D2, size, R, T, cv2.fisheye.CALIB_ZERO_DISPARITY,
        newImageSize=rect_size, balance=0.0, fov_scale=1.0)[:2]
    w, h = rect_size
    cx, cy = (w - 1) / 2.0, (h - 1) / 2.0
    B = float(np.linalg.norm(T))
    P1 = np.array([[focal, 0, cx, 0], [0, focal, cy, 0], [0, 0, 1, 0]], np.float64)
    P2 = P1.copy()
    P2[0, 3] = -focal * B
    Q = np.array([[1, 0, 0, -cx], [0, 1, 0, -cy], [0, 0, 0, focal],
                  [0, 0, 1.0 / B, 0]], np.float64)
    return R1, R2, P1, P2, Q
