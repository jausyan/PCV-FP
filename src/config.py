"""Shared settings for the stereo helper scripts (edit to match your rig)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Camera devices (index or /dev/videoN)
LEFT_CAMERA = "/dev/video4"
RIGHT_CAMERA = "/dev/video6"
WIDTH, HEIGHT = 1280, 720

# Calibration images and output
LEFT_IMG_GLOB = str(ROOT / "calibration/left/*.jpg")
RIGHT_IMG_GLOB = str(ROOT / "calibration/right/*.jpg")
LEFT_DIR = ROOT / "calibration/left"
RIGHT_DIR = ROOT / "calibration/right"
STEREO_PARAMS = str(ROOT / "stereo_params.npz")

# Checkerboard: inner corners (cols, rows) and square size in mm
CHECKERBOARD = (9, 6)
SQUARE_SIZE = 25.0
