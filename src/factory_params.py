"""TEMPORARY stand-in: build stereo_params.npz from the T265's FACTORY calibration.

Same file format as calibrate.py. Use it to get the pipeline running while your
own chessboard calibration is not good enough. For the assignment you must
submit your OWN calibration (run calibrate.py with good images and replace this).
"""
import cv2
import numpy as np
import pyrealsense2 as rs

import config
from stereo_utils import rectify_fisheye


def main():
    pipe, cfg = rs.pipeline(), rs.config()
    cfg.enable_stream(rs.stream.fisheye, 1)
    cfg.enable_stream(rs.stream.fisheye, 2)
    prof = pipe.start(cfg)
    s1 = prof.get_stream(rs.stream.fisheye, 1).as_video_stream_profile()
    s2 = prof.get_stream(rs.stream.fisheye, 2).as_video_stream_profile()
    i1, i2, ext = s1.get_intrinsics(), s2.get_intrinsics(), s1.get_extrinsics_to(s2)
    pipe.stop()

    K = lambda i: np.array([[i.fx, 0, i.ppx], [0, i.fy, i.ppy], [0, 0, 1.0]])
    D = lambda i: np.array(i.coeffs[:4], dtype=np.float64).reshape(4, 1)
    K1, D1, K2, D2 = K(i1), D(i1), K(i2), D(i2)
    R = np.array(ext.rotation, dtype=np.float64).reshape(3, 3).T   # column-major -> row-major
    T = np.array(ext.translation, dtype=np.float64).reshape(3, 1) * 1000.0  # m -> mm
    size = (i1.width, i1.height)

    R1, R2, P1, P2, Q = rectify_fisheye(K1, D1, K2, D2, R, T, size)

    np.savez(config.STEREO_PARAMS, K1=K1, D1=D1, K2=K2, D2=D2, R=R, T=T,
             R1=R1, R2=R2, P1=P1, P2=P2, Q=Q, image_size=size,
             rect_size=config.RECT_SIZE, fisheye=True, source="factory")
    print(f"Baseline {np.linalg.norm(T):.1f} mm, f={K1[0,0]:.1f}px, rectified f={P1[0,0]:.1f}px")
    print("Saved", config.STEREO_PARAMS, "(FACTORY calibration, temporary)")


if __name__ == "__main__":
    main()
