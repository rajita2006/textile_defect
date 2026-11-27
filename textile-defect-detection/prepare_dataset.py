"""
prepare_dataset.py
------------------
Converts a REAL fabric-defect dataset into YOLO format (images/ + labels/ + data.yaml).

Supported inputs
================
1) AITEX Fabric Image Database  (--format aitex)
   Download: search "AITEX fabric image database" (free, ~245 images 4096x256,
   12 defect types, pixel masks). Expected folder layout after unzipping:
       AITEX/
         Defect_images/   0001_002_00.png ...
         Mask_images/     0001_002_00_mask.png  (sometimes _mask1, _mask2)
         NODefect_images/ <subfolders>/*.png
   The long 4096x256 strips are cut into square tiles (default 256x256 with
   overlap) and every mask blob becomes a bounding box.

2) Mask folder (--format masks)
   Any dataset with  images/xxx.png  +  masks/xxx.png  (white = defect).

3) Already-labelled YOLO folder (--format yolo)
   e.g. an export from Roboflow / CVAT / LabelImg:  images/*.jpg + labels/*.txt
   This mode only does the train/val/test split and writes data.yaml.

Usage examples
==============
    python prepare_dataset.py --format aitex --src AITEX --out datasets/aitex
    python prepare_dataset.py --format aitex --src AITEX --out datasets/aitex --single-class
    python prepare_dataset.py --format masks --src my_data --out datasets/mine
    python prepare_dataset.py --format yolo  --src roboflow_export --out datasets/mine \
                              --names hole stain knot
"""
import argparse
import random
import shutil
from pathlib import Path

import cv2
import numpy as np

AITEX_CODES = {
    "002": "broken_end", "006": "broken_yarn", "010": "broken_pick",
    "016": "weft_curling", "019": "fuzzyball", "022": "cut_selvage",
    "023": "crease", "025": "warp_ball", "027": "knots",
    "029": "contamination", "030": "nep", "036": "weft_crack",
}
IMG_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


# --------------------------------------------------------------------------- helpers
def mask_to_boxes(mask: np.ndarray, min_area: int = 4):
    """Return list of (x1, y1, x2, y2) for each connected white blob."""
    _, bin_ = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)
    n, _, stats, _ = cv2.connectedComponentsWithStats(bin_, connectivity=8)
    boxes = []
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if area >= min_area:
            boxes.append((x, y, x + w, y + h))
    return boxes


def tile_positions(length: int, tile: int, overlap: float):
    if length <= tile:
        return [0]
    step = max(1, int(tile * (1 - overlap)))
    pos = list(range(0, length - tile + 1, step))
    if pos[-1] != length - tile:
        pos.append(length - tile)
    return pos


def tile_image(img, boxes_cls, tile, overlap, min_vis=0.3):
    """Yield (tile_img, yolo_lines) for every tile of img."""
    h, w = img.shape[:2]
    for ty in tile_positions(h, tile, overlap):
        for tx in tile_positions(w, tile, overlap):
            crop = img[ty:ty + tile, tx:tx + tile]
            ch, cw = crop.shape[:2]
            lines = []
            for cls, (x1, y1, x2, y2) in boxes_cls:
                ix1, iy1 = max(x1, tx), max(y1, ty)
                ix2, iy2 = min(x2, tx + cw), min(y2, ty + ch)
                if ix2 <= ix1 or iy2 <= iy1:
                    continue
                inter = (ix2 - ix1) * (iy2 - iy1)
                full = max(1, (x2 - x1) * (y2 - y1))
                # keep if enough of the defect is visible OR the clipped part is big
                if inter / full < min_vis and inter < 0.02 * cw * ch:
                    continue
                bx1, by1, bx2, by2 = ix1 - tx, iy1 - ty, ix2 - tx, iy2 - ty
                lines.append(
                    f"{cls} {(bx1 + bx2) / 2 / cw:.6f} {(by1 + by2) / 2 / ch:.6f} "
                    f"{(bx2 - bx1) / cw:.6f} {(by2 - by1) / ch:.6f}"
                )
            yield (tx, ty), crop, lines


def write_yaml(out: Path, names):
    with open(out / "data.yaml", "w") as f:
        f.write(f"path: {out.resolve().as_posix()}\n")
        f.write("train: images/train\nval: images/val\ntest: images/test\n")
        f.write(f"nc: {len(names)}\nnames:\n")
        for i, n in enumerate(names):
            f.write(f"  {i}: {n}\n")
    print(f"Wrote {out / 'data.yaml'}")


def split_of(r, val, test):
    return "test" if r < test else ("val" if r < test + val else "train")


def save(out, split, name, img, lines):
    (out / "images" / split).mkdir(parents=True, exist_ok=True)
    (out / "labels" / split).mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out / "images" / split / f"{name}.png"), img)
    (out / "labels" / split / f"{name}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))


# --------------------------------------------------------------------------- formats
def do_aitex(a):
    src, out = Path(a.src), Path(a.out)
    names = ["defect"] if a.single_class else list(AITEX_CODES.values())
    code_to_id = {c: (0 if a.single_class else i) for i, c in enumerate(AITEX_CODES)}
    stats = {"tiles": 0, "defect_tiles": 0, "boxes": 0}

    defect_imgs = sorted(p for p in (src / "Defect_images").glob("*") if p.suffix.lower() in IMG_EXT)
    clean_imgs = sorted(p for p in (src / "NODefect_images").rglob("*") if p.suffix.lower() in IMG_EXT)
    if not defect_imgs:
        raise SystemExit(f"No images found in {src / 'Defect_images'}")

    # split at the *source image* level to avoid leakage between tiles
    items = [(p, True) for p in defect_imgs] + [(p, False) for p in clean_imgs]
    random.shuffle(items)

    for p, is_defect in items:
        split = split_of(random.random(), a.val, a.test)
        img = cv2.imread(str(p), cv2.IMREAD_COLOR)
        boxes_cls = []
        if is_defect:
            code = p.stem.split("_")[1] if len(p.stem.split("_")) > 1 else None
            cls = code_to_id.get(code, 0)
            masks = list((src / "Mask_images").glob(f"{p.stem}_mask*"))
            for m in masks:
                mk = cv2.imread(str(m), cv2.IMREAD_GRAYSCALE)
                if mk is None:
                    continue
                boxes_cls += [(cls, b) for b in mask_to_boxes(mk)]
        for (tx, ty), crop, lines in tile_image(img, boxes_cls, a.tile, a.overlap):
            # keep only a fraction of empty tiles so the model doesn't drown in background
            if not lines and random.random() > a.keep_empty:
                continue
            save(out, split, f"{p.stem}_{tx}_{ty}", crop, lines)
            stats["tiles"] += 1
            stats["defect_tiles"] += bool(lines)
            stats["boxes"] += len(lines)
    write_yaml(out, names)
    print(stats)


def do_masks(a):
    src, out = Path(a.src), Path(a.out)
    names = a.names or ["defect"]
    imgs = sorted(p for p in (src / "images").glob("*") if p.suffix.lower() in IMG_EXT)
    for p in imgs:
        split = split_of(random.random(), a.val, a.test)
        img = cv2.imread(str(p))
        mfile = next((m for m in (src / "masks").glob(p.stem + ".*")), None)
        boxes = []
        if mfile is not None:
            boxes = [(0, b) for b in mask_to_boxes(cv2.imread(str(mfile), 0))]
        if a.tile and max(img.shape[:2]) > a.tile:
            for (tx, ty), crop, lines in tile_image(img, boxes, a.tile, a.overlap):
                if not lines and random.random() > a.keep_empty:
                    continue
                save(out, split, f"{p.stem}_{tx}_{ty}", crop, lines)
        else:
            h, w = img.shape[:2]
            lines = [f"0 {(x1+x2)/2/w:.6f} {(y1+y2)/2/h:.6f} {(x2-x1)/w:.6f} {(y2-y1)/h:.6f}"
                     for _, (x1, y1, x2, y2) in boxes]
            save(out, split, p.stem, img, lines)
    write_yaml(out, names)


def do_yolo(a):
    src, out = Path(a.src), Path(a.out)
    imgs = sorted(p for p in src.rglob("*") if p.suffix.lower() in IMG_EXT and "images" in p.parts)
    if not imgs:
        raise SystemExit("No images under an 'images' folder found.")
    max_cls = -1
    for p in imgs:
        split = split_of(random.random(), a.val, a.test)
        lbl = Path(str(p.parent).replace("images", "labels")) / f"{p.stem}.txt"
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)
        shutil.copy(p, out / "images" / split / p.name)
        if lbl.exists():
            shutil.copy(lbl, out / "labels" / split / lbl.name)
            for line in lbl.read_text().split("\n"):
                if line.strip():
                    max_cls = max(max_cls, int(line.split()[0]))
    names = a.names or [f"defect_{i}" for i in range(max_cls + 1)]
    write_yaml(out, names)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--format", choices=["aitex", "masks", "yolo"], required=True)
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--names", nargs="*", help="class names (masks / yolo formats)")
    ap.add_argument("--single-class", action="store_true", help="AITEX: merge all defects into 'defect'")
    ap.add_argument("--tile", type=int, default=256)
    ap.add_argument("--overlap", type=float, default=0.25)
    ap.add_argument("--keep-empty", type=float, default=0.15, help="fraction of defect-free tiles to keep")
    ap.add_argument("--val", type=float, default=0.15)
    ap.add_argument("--test", type=float, default=0.10)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    random.seed(a.seed)
    {"aitex": do_aitex, "masks": do_masks, "yolo": do_yolo}[a.format](a)


if __name__ == "__main__":
    main()
