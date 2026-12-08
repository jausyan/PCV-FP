"""Stereo camera sources: RealSense T265 (two fisheye imagers) or two UVC cams."""
import cv2
import numpy as np

import config


class T265Source:
    """Left/right = fisheye1/fisheye2 from one pipeline (hardware-synchronised)."""

    def __init__(self):
        import pyrealsense2 as rs
        self.rs = rs
        w, h = config.T265_SIZE
        cfg = rs.config()
        cfg.enable_stream(rs.stream.fisheye, 1)
        cfg.enable_stream(rs.stream.fisheye, 2)
        self.pipe = rs.pipeline()
        try:
            self.pipe.start(cfg)
        except RuntimeError as e:
            raise SystemExit(f"Cannot start T265: {e}\n"
                             "Check the USB 3 cable/port and the udev rules.")
        self.size = (w, h)
        self.fps = 30.0

    def read(self):
        try:
            fs = self.pipe.wait_for_frames(5000)
        except RuntimeError:
            return False, None, None
        l = np.asanyarray(fs.get_fisheye_frame(1).get_data())
        r = np.asanyarray(fs.get_fisheye_frame(2).get_data())
        return True, cv2.cvtColor(l, cv2.COLOR_GRAY2BGR), cv2.cvtColor(r, cv2.COLOR_GRAY2BGR)

    def release(self):
        self.pipe.stop()


class UVCSource:
    def __init__(self):
        self.cams = []
        for src in (config.LEFT_CAMERA, config.RIGHT_CAMERA):
            c = cv2.VideoCapture(src)
            c.set(cv2.CAP_PROP_FRAME_WIDTH, config.WIDTH)
            c.set(cv2.CAP_PROP_FRAME_HEIGHT, config.HEIGHT)
            if not c.isOpened():
                raise SystemExit(f"Cannot open camera {src}")
            self.cams.append(c)
        self.size = (config.WIDTH, config.HEIGHT)
        self.fps = self.cams[0].get(cv2.CAP_PROP_FPS) or 30.0

    def read(self):
        for c in self.cams:
            c.grab()
        (ok_l, l), (ok_r, r) = (c.retrieve() for c in self.cams)
        return ok_l and ok_r, l, r

    def release(self):
        for c in self.cams:
            c.release()


def open_source():
    return T265Source() if config.SOURCE == "t265" else UVCSource()
