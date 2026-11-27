"""
generate_synthetic.py
---------------------
Creates a small *synthetic* fabric-defect dataset in YOLO format so you can test
the full pipeline (train -> real-time detect) before you have real data.

Defect classes generated:
    0 hole        - dark irregular blob
    1 stain       - soft-edged discoloured patch
    2 broken_yarn - thin line along warp or weft
    3 knot        - small bright/dark lump

Usage:
    python generate_synthetic.py --out datasets/synthetic --n 600
"""
import argparse
import random
from pathlib import Path

import cv2
import numpy as np

CLASSES = ["hole", "stain", "broken_yarn", "knot"]


def make_fabric(size: int) -> np.ndarray:
    """Procedural woven-fabric texture (plain weave + noise + colour)."""
    period = random.randint(4, 9)
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    warp = np.sin(2 * np.pi * xx / period)
    weft = np.sin(2 * np.pi * yy / period)
    weave = 0.5 + 0.25 * warp * np.sign(weft) + 0.15 * weft
    noise = cv2.GaussianBlur(np.random.rand(size, size).astype(np.float32), (0, 0), 1.2)
    tex = np.clip(weave * 0.8 + noise * 0.2, 0, 1)
    base = np.array([random.uniform(0.3, 1.0) for _ in range(3)], dtype=np.float32)
    img = (tex[..., None] * base[None, None, :] * 255).astype(np.uint8)
    # random illumination gradient (realistic for camera setups)
    grad = np.linspace(random.uniform(0.8, 1.0), random.uniform(0.9, 1.1), size, dtype=np.float32)
    img = np.clip(img * grad[:, None, None], 0, 255).astype(np.uint8)
    return img


def add_defect(img: np.ndarray, cls: int):
    h, w = img.shape[:2]
    mask = np.zeros((h, w), np.uint8)
    if cls == 0:  # hole
        cx, cy = random.randint(30, w - 30), random.randint(30, h - 30)
        pts = []
        r = random.randint(6, 22)
        for a in np.linspace(0, 2 * np.pi, 12, endpoint=False):
            rr = r * random.uniform(0.6, 1.3)
            pts.append([cx + rr * np.cos(a), cy + rr * np.sin(a)])
        cv2.fillPoly(mask, [np.int32(pts)], 255)
        img[mask > 0] = (img[mask > 0] * 0.15).astype(np.uint8)
    elif cls == 1:  # stain
        cx, cy = random.randint(30, w - 30), random.randint(30, h - 30)
        ax, ay = random.randint(10, 35), random.randint(10, 35)
        cv2.ellipse(mask, (cx, cy), (ax, ay), random.randint(0, 180), 0, 360, 255, -1)
        soft = cv2.GaussianBlur(mask.astype(np.float32) / 255, (0, 0), 5)[..., None]
        tint = np.array([random.randint(20, 120) for _ in range(3)], np.float32)
        img[:] = np.clip(img * (1 - 0.6 * soft) + tint * 0.6 * soft, 0, 255).astype(np.uint8)
    elif cls == 2:  # broken yarn (line)
        thick = random.randint(1, 3)
        if random.random() < 0.5:
            x = random.randint(10, w - 10)
            y1 = random.randint(0, h // 2)
            y2 = random.randint(y1 + 40, h)
            cv2.line(mask, (x, y1), (x + random.randint(-3, 3), y2), 255, thick)
        else:
            y = random.randint(10, h - 10)
            x1 = random.randint(0, w // 2)
            x2 = random.randint(x1 + 40, w)
            cv2.line(mask, (x1, y), (x2, y + random.randint(-3, 3)), 255, thick)
        val = 20 if random.random() < 0.5 else 235
        img[mask > 0] = val
    else:  # knot
        cx, cy = random.randint(15, w - 15), random.randint(15, h - 15)
        r = random.randint(3, 7)
        cv2.circle(mask, (cx, cy), r, 255, -1)
        val = random.choice([15, 245])
        img[mask > 0] = val
    ys, xs = np.where(mask > 0)
    pad = 2
    x1, y1 = max(xs.min() - pad, 0), max(ys.min() - pad, 0)
    x2, y2 = min(xs.max() + pad, w - 1), min(ys.max() + pad, h - 1)
    return img, (cls, (x1 + x2) / 2 / w, (y1 + y2) / 2 / h, (x2 - x1) / w, (y2 - y1) / h)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="datasets/synthetic")
    ap.add_argument("--n", type=int, default=600, help="total images")
    ap.add_argument("--size", type=int, default=320)
    ap.add_argument("--clean-frac", type=float, default=0.15, help="fraction of defect-free images")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    random.seed(a.seed)
    np.random.seed(a.seed)

    out = Path(a.out)
    for i in range(a.n):
        split = "train" if i < a.n * 0.8 else ("val" if i < a.n * 0.9 else "test")
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)
        img = make_fabric(a.size)
        labels = []
        if random.random() > a.clean_frac:
            for _ in range(random.randint(1, 3)):
                img, lab = add_defect(img, random.randrange(len(CLASSES)))
                labels.append(lab)
        name = f"syn_{i:05d}"
        cv2.imwrite(str(out / "images" / split / f"{name}.jpg"), img)
        with open(out / "labels" / split / f"{name}.txt", "w") as f:
            for c, x, y, bw, bh in labels:
                f.write(f"{c} {x:.6f} {y:.6f} {bw:.6f} {bh:.6f}\n")

    write_yaml(out, CLASSES)
    print(f"Synthetic dataset written to {out.resolve()}")


def write_yaml(out: Path, classes):
    yml = out / "data.yaml"
    with open(yml, "w") as f:
        f.write(f"path: {out.resolve().as_posix()}\n")
        f.write("train: images/train\nval: images/val\ntest: images/test\n")
        f.write(f"nc: {len(classes)}\nnames:\n")
        for i, c in enumerate(classes):
            f.write(f"  {i}: {c}\n")
    print(f"Wrote {yml}")


if __name__ == "__main__":
    main()
