"""Shared settings for the stereo helper scripts (edit to match your rig)."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Camera source: "t265" (RealSense T265, both fisheye imagers via pyrealsense2)
# or "uvc" (two ordinary cameras, device paths below)
SOURCE = "t265"
# Lens model used by calibrate.py / rectification: "fisheye" (T265) or "pinhole"
MODEL = "fisheye" if SOURCE == "t265" else "pinhole"

# Camera devices for SOURCE = "uvc" (index or /dev/videoN)
LEFT_CAMERA = "/dev/video4"
RIGHT_CAMERA = "/dev/video6"
WIDTH, HEIGHT = 1280, 720   # uvc only; T265 is fixed at 848x800
T265_SIZE = (848, 800)
RECT_SIZE = (640, 480)      # fisheye: size of the rectified (pinhole) image
RECT_FOCAL = 300.0          # focal length (px) of the rectified pinhole image; bigger = narrower view, finer depth

# Calibration images and output
LEFT_IMG_GLOB = str(ROOT / "calibration/left/*.jpg")
RIGHT_IMG_GLOB = str(ROOT / "calibration/right/*.jpg")
LEFT_DIR = ROOT / "calibration/left"
RIGHT_DIR = ROOT / "calibration/right"
STEREO_PARAMS = os.environ.get("STEREO_PARAMS", str(ROOT / "stereo_params.npz"))

# Checkerboard: inner corners (cols, rows) and square size in mm (MEASURE your printed board!)
CHECKERBOARD = (10, 7)
SQUARE_SIZE = 25.0

# Stereo videos (recorded by record.py): one file per camera, same frame count
VIDEO_DIR = ROOT / "videos"
LEFT_VIDEO = str(VIDEO_DIR / "left.avi")
RIGHT_VIDEO = str(VIDEO_DIR / "right.avi")
