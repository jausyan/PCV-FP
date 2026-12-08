# Sample / proof files

Small subset of the generated data (the full data is git-ignored; regenerate with `src/`).

| Path | What it shows |
|---|---|
| `calibration/left`, `calibration/right` | 4 of the chessboard image pairs from the T265 (848x800), board = 10x7 inner corners |
| `calibration/corners/pair_*.jpg` | the same pairs with the detected chessboard corners drawn (left | right) |
| `rectification/rectify_demo.jpg` | before/after rectification: after, the same points lie on the same green row in both images |

Regenerate: `python src/capture.py` -> `python src/calibrate.py` -> `python src/rectify_demo.py`.
