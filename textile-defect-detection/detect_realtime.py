"""
detect_realtime.py
------------------
Real-time fabric defect detection from a webcam, USB/industrial camera,
IP/RTSP camera, video file, or a folder of images.

Features
  * live bounding boxes + class + confidence
  * FPS counter and big PASS / DEFECT status banner
  * running count of defects per class
  * auto-saves a snapshot of every defect event + a CSV log (for QC reports)
  * optional tiling for high-resolution line-scan cameras (small defects)
  * threaded frame grabbing so the camera never lags behind
  * optional audible beep on defect

Keyboard (window mode):  q = quit | p = pause | s = snapshot | + / - = confidence

Usage:
    python detect_realtime.py --weights runs/textile/exp/weights/best.pt --source 0
    python detect_realtime.py --weights best.pt --source fabric_video.mp4 --save out.mp4
    python detect_realtime.py --weights best.pt --source rtsp://192.168.1.20/stream
    python detect_realtime.py --weights best.pt --source test_images/ --headless --save out.mp4
    python detect_realtime.py --weights best.pt --source 0 --tile 640   # hi-res camera
"""
import argparse
import csv
import sys
import threading
import time
from collections import Counter, deque
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO

IMG_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
PALETTE = [(56, 56, 255), (31, 112, 255), (29, 178, 255), (49, 210, 207), (10, 249, 72),
           (23, 204, 146), (134, 219, 61), (211, 188, 0), (255, 148, 0), (255, 55, 147),
           (199, 55, 255), (168, 153, 44)]


# --------------------------------------------------------------------------- sources
class ThreadedCamera:
    """Always holds the newest frame; avoids buffer lag on live cameras."""

    def __init__(self, src, width=None, height=None):
        self.cap = cv2.VideoCapture(src)
        if width:
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        if height:
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if not self.cap.isOpened():
            raise SystemExit(f"Cannot open camera/stream: {src}")
        self.ok, self.frame = self.cap.read()
        self.lock = threading.Lock()
        self.running = True
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        while self.running:
            ok, f = self.cap.read()
            with self.lock:
                self.ok, self.frame = ok, f
            if not ok:
                time.sleep(0.01)

    def read(self):
        with self.lock:
            return self.ok, None if self.frame is None else self.frame.copy()

    def fps(self):
        return self.cap.get(cv2.CAP_PROP_FPS) or 30

    def release(self):
        self.running = False
        self.cap.release()


class VideoFile:
    def __init__(self, path):
        self.cap = cv2.VideoCapture(path)
        if not self.cap.isOpened():
            raise SystemExit(f"Cannot open video: {path}")

    def read(self):
        return self.cap.read()

    def fps(self):
        return self.cap.get(cv2.CAP_PROP_FPS) or 25

    def release(self):
        self.cap.release()


class ImageFolder:
    def __init__(self, path):
        self.files = sorted(p for p in Path(path).rglob("*") if p.suffix.lower() in IMG_EXT)
        if not self.files:
            raise SystemExit(f"No images in {path}")
        self.i = 0

    def read(self):
        if self.i >= len(self.files):
            return False, None
        f = cv2.imread(str(self.files[self.i]))
        self.i += 1
        return True, f

    def fps(self):
        return 5

    def release(self):
        pass


def open_source(src, w, h):
    if src.isdigit():
        return ThreadedCamera(int(src), w, h), True
    if src.lower().startswith(("rtsp://", "http://", "https://")):
        return ThreadedCamera(src), True
    if Path(src).is_dir():
        return ImageFolder(src), False
    return VideoFile(src), False


# --------------------------------------------------------------------------- inference
def predict(model, frame, conf, iou, imgsz, device, half, tile=0, overlap=0.2):
    """Returns Nx6 array [x1,y1,x2,y2,conf,cls] in frame coordinates."""
    if not tile or max(frame.shape[:2]) <= tile:
        r = model.predict(frame, conf=conf, iou=iou, imgsz=imgsz, device=device,
                          verbose=False)[0]
        return r.boxes.data.cpu().numpy() if len(r.boxes) else np.zeros((0, 6))

    # --- tiled inference for high-resolution frames ---
    h, w = frame.shape[:2]
    step = int(tile * (1 - overlap))
    xs = list(range(0, max(w - tile, 0) + 1, step)) or [0]
    ys = list(range(0, max(h - tile, 0) + 1, step)) or [0]
    if xs[-1] + tile < w:
        xs.append(w - tile)
    if ys[-1] + tile < h:
        ys.append(h - tile)
    crops, offs = [], []
    for y in ys:
        for x in xs:
            crops.append(frame[y:y + tile, x:x + tile])
            offs.append((x, y))
    results = model.predict(crops, conf=conf, iou=iou, imgsz=imgsz, device=device,
                            verbose=False)
    dets = []
    for r, (ox, oy) in zip(results, offs):
        if len(r.boxes):
            d = r.boxes.data.cpu().numpy().copy()
            d[:, [0, 2]] += ox
            d[:, [1, 3]] += oy
            dets.append(d)
    if not dets:
        return np.zeros((0, 6))
    dets = np.concatenate(dets)
    # merge duplicates from overlapping tiles (class-aware NMS)
    import torchvision
    t = torch.from_numpy(dets).float()
    keep = torchvision.ops.batched_nms(t[:, :4], t[:, 4], t[:, 5].long(), iou)
    return dets[keep.numpy()]


# --------------------------------------------------------------------------- drawing
def draw(frame, dets, names, fps, conf, totals, paused):
    out = frame
    for x1, y1, x2, y2, c, k in dets:
        k = int(k)
        col = PALETTE[k % len(PALETTE)]
        p1, p2 = (int(x1), int(y1)), (int(x2), int(y2))
        cv2.rectangle(out, p1, p2, col, 2)
        label = f"{names[k]} {c:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        # put label above the box, or inside it if that would hide under the banner
        ty = p1[1] if p1[1] - th - 4 > 36 else p1[1] + th + 4
        cv2.rectangle(out, (p1[0], ty - th - 4), (p1[0] + tw + 4, ty), col, -1)
        cv2.putText(out, label, (p1[0] + 2, ty - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (255, 255, 255), 1, cv2.LINE_AA)

    h, w = out.shape[:2]
    status_def = len(dets) > 0
    banner = (0, 0, 200) if status_def else (0, 150, 0)
    cv2.rectangle(out, (0, 0), (w, 34), banner, -1)
    txt = f"DEFECT x{len(dets)}" if status_def else "PASS"
    cv2.putText(out, txt, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2, cv2.LINE_AA)
    info = f"FPS {fps:5.1f} | conf {conf:.2f}" + (" | PAUSED" if paused else "")
    (iw, _), _ = cv2.getTextSize(info, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
    cv2.putText(out, info, (w - iw - 10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)

    # per-class running totals (bottom-left)
    y = h - 10
    for name, n in sorted(totals.items(), key=lambda kv: -kv[1])[:6]:
        s = f"{name}: {n}"
        cv2.putText(out, s, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(out, s, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        y -= 20
    return out


def beep():
    try:
        if sys.platform.startswith("win"):
            import winsound
            winsound.Beep(1500, 120)
        else:
            print("\a", end="", flush=True)
    except Exception:
        pass


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--source", default="0", help="0/1.. webcam | video | rtsp url | image folder")
    ap.add_argument("--conf", type=float, default=0.35)
    ap.add_argument("--iou", type=float, default=0.45)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--tile", type=int, default=0, help="tile size for hi-res frames (0 = off)")
    ap.add_argument("--cam-width", type=int)
    ap.add_argument("--cam-height", type=int)
    ap.add_argument("--save", help="write annotated video to this .mp4")
    ap.add_argument("--headless", action="store_true", help="no display window")
    ap.add_argument("--log-dir", default="defect_logs")
    ap.add_argument("--cooldown", type=float, default=1.0, help="seconds between saved defect events")
    ap.add_argument("--beep", action="store_true")
    ap.add_argument("--device", default="auto", help="auto | mps (Apple GPU) | cpu | 0 (NVIDIA)")
    ap.add_argument("--max-frames", type=int, default=0, help="stop after N frames (0 = run forever)")
    a = ap.parse_args()

    device = 0 if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    if a.device != "auto":
        device = int(a.device) if a.device.isdigit() else a.device
    half = device == 0
    model = YOLO(a.weights)
    names = model.names
    print(f"Model classes: {names} | device: {device}")

    src, live = open_source(a.source, a.cam_width, a.cam_height)

    # warm-up so first frame isn't slow
    model.predict(np.zeros((a.imgsz, a.imgsz, 3), np.uint8), imgsz=a.imgsz, device=device,
                  verbose=False)

    log_dir = Path(a.log_dir) / datetime.now().strftime("%Y%m%d_%H%M%S")
    (log_dir / "snapshots").mkdir(parents=True, exist_ok=True)
    csv_f = open(log_dir / "defects.csv", "w", newline="")
    log = csv.writer(csv_f)
    log.writerow(["timestamp", "frame", "class", "confidence", "x1", "y1", "x2", "y2", "snapshot"])

    writer = None
    out_size = None
    totals = Counter()
    times = deque(maxlen=30)
    conf = a.conf
    paused = False
    last_event = 0.0
    frame_id = 0
    last_vis = None
    show = not a.headless

    try:
        while True:
            if not paused:
                ok, frame = src.read()
                if not ok or frame is None:
                    if live:
                        continue
                    break
                frame_id += 1
                t0 = time.perf_counter()
                dets = predict(model, frame, conf, a.iou, a.imgsz, device, half, a.tile)
                times.append(time.perf_counter() - t0)
                fps = len(times) / max(sum(times), 1e-6)

                now = time.time()
                if len(dets) and now - last_event >= a.cooldown:
                    last_event = now
                    for d in dets:
                        totals[names[int(d[5])]] += 1
                    snap = log_dir / "snapshots" / f"frame{frame_id:06d}.jpg"
                    vis_snap = draw(frame.copy(), dets, names, fps, conf, totals, False)
                    cv2.imwrite(str(snap), vis_snap)
                    ts = datetime.now().isoformat(timespec="milliseconds")
                    for x1, y1, x2, y2, c, k in dets:
                        log.writerow([ts, frame_id, names[int(k)], f"{c:.3f}",
                                      int(x1), int(y1), int(x2), int(y2), snap.name])
                    csv_f.flush()
                    if a.beep:
                        beep()

                last_vis = draw(frame, dets, names, fps, conf, totals, paused)

                if a.save:
                    if writer is None:
                        h, w = last_vis.shape[:2]
                        writer = cv2.VideoWriter(a.save, cv2.VideoWriter_fourcc(*"mp4v"),
                                                 src.fps(), (w, h))
                        out_size = (w, h)
                    if (last_vis.shape[1], last_vis.shape[0]) != out_size:
                        last_vis = cv2.resize(last_vis, out_size)
                    writer.write(last_vis)

                if a.max_frames and frame_id >= a.max_frames:
                    break

            if show and last_vis is not None:
                cv2.imshow("Textile Defect Detection", last_vis)
                key = cv2.waitKey(1 if not isinstance(src, ImageFolder) else 300) & 0xFF
                if key in (ord("q"), 27):
                    break
                elif key == ord("p"):
                    paused = not paused
                elif key == ord("s"):
                    p = log_dir / "snapshots" / f"manual_{frame_id:06d}.jpg"
                    cv2.imwrite(str(p), last_vis)
                    print(f"saved {p}")
                elif key in (ord("+"), ord("=")):
                    conf = min(conf + 0.05, 0.95)
                elif key in (ord("-"), ord("_")):
                    conf = max(conf - 0.05, 0.05)
            elif paused:
                time.sleep(0.05)
    except KeyboardInterrupt:
        pass
    finally:
        src.release()
        if writer:
            writer.release()
        csv_f.close()
        if show:
            cv2.destroyAllWindows()

    avg_fps = len(times) / max(sum(times), 1e-6) if times else 0
    print(f"\nProcessed {frame_id} frames | model FPS ~{avg_fps:.1f}")
    print(f"Defects counted: {dict(totals) or 'none'}")
    print(f"Log + snapshots: {log_dir.resolve()}")


if __name__ == "__main__":
    main()
