"""Compare program output with manual (ground truth) measurements.

python src/evaluate.py --person-height 170 --obj-width 8 --obj-height 20 --obj-length 8
Reads measurements.csv (median per column), prints error table (cm, %).
"""
import argparse
import csv

import numpy as np

import config


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=str(config.ROOT / "measurements.csv"))
    ap.add_argument("--person-height", type=float)
    ap.add_argument("--obj-width", type=float)
    ap.add_argument("--obj-height", type=float)
    ap.add_argument("--obj-length", type=float)
    ap.add_argument("--person-dist", type=float, help="tape-measured distance, cm")
    ap.add_argument("--obj-dist", type=float)
    a = ap.parse_args()

    with open(a.csv) as fh:
        rd = csv.DictReader(fh)
        cols = {k: [] for k in rd.fieldnames}
        for row in rd:
            for k, v in row.items():
                if v != "": cols[k].append(float(v))

    truth = {"person_height": (a.person_height, "Person height"),
             "person_dist": (a.person_dist, "Person distance"),
             "object_width": (a.obj_width, "Object width"),
             "object_height": (a.obj_height, "Object height"),
             "object_length": (a.obj_length, "Object length"),
             "object_dist": (a.obj_dist, "Object distance")}

    print(f"{'Quantity':18s}{'Manual':>9s}{'Program':>9s}{'Err cm':>9s}{'Err %':>8s}")
    for key, (gt, name) in truth.items():
        if gt is None: continue
        vals = cols.get(key, [])
        if not vals:
            print(f"{name:18s}{gt:9.1f}      n/a"); continue
        m = float(np.median(vals))
        print(f"{name:18s}{gt:9.1f}{m:9.1f}{m - gt:9.1f}{100 * (m - gt) / gt:8.1f}")


if __name__ == "__main__":
    main()
