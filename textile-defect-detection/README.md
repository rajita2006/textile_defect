# Image-Based Detection of Textile Defects (Real-Time, Deep Learning)

A complete deep-learning pipeline that detects defects on fabric (holes, stains,
broken yarns, knots, …) **in real time** from a webcam, industrial camera,
IP/RTSP stream, or video, using a YOLO object detector fine-tuned with transfer learning.

```
camera / video ─► frame grabber (thread) ─► YOLO detector ─► boxes + class + confidence
                                                        │
                                ┌───────────────────────┼─────────────────────────┐
                                ▼                       ▼                         ▼
                      live display (PASS/DEFECT,   snapshot of every       CSV log for
                      FPS, per-class counts)       defect event            QC report
```

## Project files

| File | Purpose |
|---|---|
| `generate_synthetic.py` | Makes a synthetic fabric-defect dataset so you can test everything immediately |
| `prepare_dataset.py` | Converts a **real** dataset (AITEX, mask-based, or Roboflow/YOLO export) to YOLO format |
| `train.py` | Fine-tunes YOLO (pretrained on COCO) with textile-specific augmentation |
| `detect_realtime.py` | Real-time detection app (webcam / video / RTSP / image folder) |
| `make_demo_video.py` | Builds a "fabric moving on a conveyor" video for demos without a camera |
| `runs/textile/synth/weights/best.pt` | A demo model already trained on the synthetic data |

## 1. Setup

```bash
python -m venv venv
venv\Scripts\activate          # Windows   (Linux/Mac: source venv/bin/activate)
pip install -r requirements.txt
```
Have an NVIDIA GPU? Install the CUDA build of PyTorch first from https://pytorch.org.
No GPU? Train on **Google Colab** (free GPU) and run detection on your laptop — the
detector runs ~30 FPS on an ordinary CPU.

## 2. Quick demo (5 minutes, no data needed)

```bash
python detect_realtime.py --weights runs/textile/synth/weights/best.pt --source demo_fabric.mp4 --imgsz 320
```
Or point it at your webcam with `--source 0` and hold up a printed defect image.

## 3. Use a real dataset

**Recommended: AITEX Fabric Image Database** (12 defect types, pixel masks, free).
Other options: TILDA textile texture database, ZJU-Leaper, or Kaggle "fabric defect"
datasets; or photograph your own fabric and label it in Roboflow / LabelImg (export "YOLO").

```bash
# AITEX → 256x256 tiles with bounding boxes from the masks
python prepare_dataset.py --format aitex --src AITEX --out datasets/aitex
#   (AITEX has few images per class; --single-class "defect" usually gives better accuracy)
python prepare_dataset.py --format aitex --src AITEX --out datasets/aitex1 --single-class

# Your own Roboflow/LabelImg export
python prepare_dataset.py --format yolo --src my_export --out datasets/mine --names hole stain knot
```

## 4. Train

```bash
python train.py --data datasets/aitex1/data.yaml --model yolo11s.pt --epochs 150 --imgsz 640
```
* `yolo11n.pt` = fastest (best for real-time on CPU / Jetson / Raspberry Pi)
* `yolo11s.pt` / `yolo11m.pt` = more accurate, need a GPU for real-time
* Results (mAP, precision, recall, confusion matrix, PR curves, sample predictions) are
  saved in `runs/textile/<name>/` — use these graphs in your report.

## 5. Real-time detection

```bash
python detect_realtime.py --weights runs/textile/exp/weights/best.pt --source 0          # webcam
python detect_realtime.py --weights best.pt --source video.mp4 --save result.mp4          # video
python detect_realtime.py --weights best.pt --source rtsp://192.168.1.20/stream --beep    # IP cam
python detect_realtime.py --weights best.pt --source 0 --cam-width 1920 --cam-height 1080 --tile 640  # tiny defects
```
Keys: **q** quit · **p** pause · **s** snapshot · **+ / -** change confidence threshold.
Every defect event is saved to `defect_logs/<date_time>/` (annotated snapshot + `defects.csv`).

**Tip — tiling:** AITEX-style models are trained on 256-px tiles. If your camera frame is
much larger than the defects, use `--tile 256` (or 320/640) so small defects stay visible.

## Results on the synthetic set (sanity check, CPU, 10 epochs, 320 px)

| Metric | Value |
|---|---|
| mAP@0.5 | 0.97 |
| Precision | 0.95 |
| Recall | 0.95 |
| Speed (2-core CPU, YOLO11n, 640×480) | ~29 FPS |

These numbers only prove the pipeline works; report your **real-dataset** numbers in the project.

## Methodology (for your report)

1. **Problem** – manual fabric inspection is slow, tiring and inconsistent (studies commonly cite human inspectors catching only about 60–70% of defects).
2. **Data** – fabric images with annotated defects; long line-scan images are tiled into square patches; split by source image to avoid leakage.
3. **Model** – single-stage CNN detector (YOLO: CSP backbone + PAN neck + decoupled anchor-free head), initialised from COCO weights (transfer learning).
4. **Augmentation** – horizontal/vertical flips, HSV jitter (dye/lighting), mosaic, mixup, scale; no rotation, to keep warp/weft geometry.
5. **Training** – SGD/AdamW (auto), cosine LR, early stopping on validation mAP.
6. **Evaluation** – precision, recall, mAP@0.5, mAP@0.5:0.95, confusion matrix, FPS.
7. **Deployment** – threaded capture + optimized inference loop, PASS/DEFECT decision, event logging.

**Possible extensions:** export to ONNX/TensorRT (`yolo export model=best.pt format=onnx`) for faster
inference; run on a Jetson Nano / Raspberry Pi 5; add a segmentation model (`yolo11n-seg.pt`) to measure
defect area; anomaly detection (PatchCore / autoencoder) trained only on defect-free fabric when
defect samples are scarce.
