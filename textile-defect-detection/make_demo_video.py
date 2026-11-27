"""
make_demo_video.py
------------------
Builds a "fabric moving on a conveyor" video from a folder of images, so you can
demo real-time detection without a camera.

Usage:
    python make_demo_video.py --images datasets/synthetic/images/test --out demo_fabric.mp4
    python detect_realtime.py --weights runs/textile/exp/weights/best.pt --source demo_fabric.mp4
"""
import argparse
from pathlib import Path

import cv2
import numpy as np

IMG_EXT = {".png", ".jpg", ".jpeg", ".bmp"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True)
    ap.add_argument("--out", default="demo_fabric.mp4")
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--speed", type=int, default=6, help="pixels the fabric moves per frame")
    ap.add_argument("--fps", type=int, default=30)
    a = ap.parse_args()

    files = sorted(p for p in Path(a.images).glob("*") if p.suffix.lower() in IMG_EXT)
    if not files:
        raise SystemExit("no images found")
    tiles_per_row = 2
    tw = a.width // tiles_per_row
    rows = []
    for i in range(0, len(files) - tiles_per_row + 1, tiles_per_row):
        row = [cv2.resize(cv2.imread(str(f)), (tw, tw)) for f in files[i:i + tiles_per_row]]
        rows.append(np.hstack(row))
    strip = np.vstack(rows)
    strip = np.vstack([strip, strip[: a.height]])  # seamless end

    vw = cv2.VideoWriter(a.out, cv2.VideoWriter_fourcc(*"mp4v"), a.fps, (a.width, a.height))
    n = 0
    for y in range(0, strip.shape[0] - a.height, a.speed):
        vw.write(strip[y:y + a.height, : a.width])
        n += 1
    vw.release()
    print(f"wrote {a.out}  ({n} frames, {n / a.fps:.1f}s)")


if __name__ == "__main__":
    main()
