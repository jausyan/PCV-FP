"""Record the stereo video used for measurement (left.avi + right.avi).

Keys: r = start/stop recording, q = quit.
"""
import cv2

import config
from cameras import open_source


def main():
    config.VIDEO_DIR.mkdir(parents=True, exist_ok=True)
    src = open_source()
    fourcc = cv2.VideoWriter_fourcc(*"MJPG")
    wl = wr = None

    while True:
        ok, left, right = src.read()
        if not ok:
            break
        if wl:
            wl.write(left); wr.write(right)

        view = left.copy()
        cv2.putText(view, "REC" if wl else "press r to record", (30, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255) if wl else (0, 255, 0), 2)
        cv2.imshow("Left", view)
        cv2.imshow("Right", right)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("r"):
            if wl:
                wl.release(); wr.release(); wl = wr = None
                print("Saved", config.LEFT_VIDEO, config.RIGHT_VIDEO)
            else:
                h, w = left.shape[:2]
                wl = cv2.VideoWriter(config.LEFT_VIDEO, fourcc, src.fps, (w, h))
                wr = cv2.VideoWriter(config.RIGHT_VIDEO, fourcc, src.fps, (w, h))

    for w in (wl, wr):
        if w: w.release()
    src.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
