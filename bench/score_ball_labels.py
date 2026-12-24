"""Score YOLO ball detection against hand-labelled ball positions.

Uses the Volleyball Dataset (Ibrahim et al., CVPR 2016) frames with the ball labels
added by Perez et al. (Pattern Recognition 2022), the volleyball data that WASB-SBDT
uses. Neither is in this repo, and the data licence is not stated: check before
publishing results.

    python bench/score_ball_labels.py --frames videos_sample/ --labels volleyball_ball_annotation/ \
        --weights weights/ --out outputs/ball_vs_labels.json

Add --rfdetr nano,small,medium to score RF-DETR sizes too (pip install rfdetr), and
--no-yolo to skip the YOLO models.

--frames: sequence folders <match>/<sequence>/<frame>.jpg (41 frames each), e.g. the
52.6 MB videos_sample.zip or the full 58 GB volleyball_.zip.
--labels: <match>/<sequence>.txt, 41 lines of "x y" (ball centre; "0 0" = out of sight).

For each model and picture size it reports, over the frames with a labelled ball:
  found   share where any ball detection (score >= 0.1) is within 10 px of the label
  top     share where the highest-scoring ball detection is within 10 px
  stray   ball detections per frame more than 20 px from the label (all frames)
"""
import argparse
import json
import os
import time

import cv2
import numpy as np
import torch

MODELS = ["yolo11n", "yolo11s", "yolo11m", "yolo11l", "yolo11x", "yolo26n", "yolo26s", "yolo26m"]
SIZES = [640, 1280]
BALL = 32  # COCO "sports ball" (YOLO numbering)
RFDETR_BALL = 37  # the same class in RF-DETR's numbering


def load(frames_dir, labels_dir):
    frames, labels, seqs = [], [], []
    for match in sorted(os.listdir(frames_dir), key=lambda s: (len(s), s)):
        mdir = os.path.join(frames_dir, match)
        if not os.path.isdir(mdir):
            continue
        for seq in sorted(os.listdir(mdir)):
            lab_path = os.path.join(labels_dir, match, f"{seq}.txt")
            sdir = os.path.join(mdir, seq)
            if not (os.path.isdir(sdir) and os.path.exists(lab_path)):
                continue
            imgs = sorted(f for f in os.listdir(sdir) if f.endswith(".jpg"))
            lab = [tuple(map(int, line.split())) for line in open(lab_path) if line.strip()]
            if len(imgs) != len(lab):
                print(f"skip {match}/{seq}: {len(imgs)} frames, {len(lab)} labels")
                continue
            frames += [os.path.join(sdir, f) for f in imgs]
            labels += lab
            seqs.append(f"{match}/{seq}")
    return frames, np.array(labels, float), seqs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--weights", default="weights")
    ap.add_argument("--out", default="outputs/ball_vs_labels.json")
    ap.add_argument("--rfdetr", default="", help="RF-DETR sizes to score too, e.g. nano,small,medium")
    ap.add_argument("--no-yolo", action="store_true", help="skip the YOLO models")
    args = ap.parse_args()
    device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")

    paths, labels, seqs = load(args.frames, args.labels)
    seen = np.flatnonzero(labels.any(axis=1))
    print(f"{len(seqs)} sequences, {len(paths)} frames, ball labelled in {len(seen)}")
    images = [cv2.imread(p) for p in paths]

    results = {"sequences": seqs, "frames": len(paths), "labelled": int(len(seen)), "models": {}}

    def record(key, dets, times):
        dist = [np.hypot(d[:, 0] - labels[i, 0], d[:, 1] - labels[i, 1]) for i, d in enumerate(dets)]
        found = np.mean([len(dist[i]) and dist[i].min() <= 10 for i in seen])
        top = np.mean([len(dist[i]) and dist[i][dets[i][:, 2].argmax()] <= 10 for i in seen])
        stray = np.mean([(dist[i] > 20).sum() if labels[i].any() else len(dets[i]) for i in range(len(dets))])
        r = dict(fps=round(1 / float(np.median(times[5:])), 1), found=round(found * 100), top=round(top * 100),
                 stray=round(float(stray), 2))
        results["models"][key] = r
        print(f"{key:14s}  found {r['found']:3d}%  top {r['top']:3d}%  stray {r['stray']:.2f}  {r['fps']} fps")

    if not args.no_yolo:
        from ultralytics import YOLO
        for name in MODELS:
            w = os.path.join(args.weights, f"{name}.pt")
            model = YOLO(w if os.path.exists(w) else f"{name}.pt")
            for size in SIZES:
                dets, times = [], []
                for img in images:
                    t = time.perf_counter()
                    b = model.predict(img, imgsz=size, conf=0.05, classes=[BALL], device=device, verbose=False)[0].boxes
                    times.append(time.perf_counter() - t)
                    d = np.c_[b.xywh.cpu().numpy()[:, :2], b.conf.cpu().numpy()] if len(b) else np.zeros((0, 3))
                    dets.append(d[d[:, 2] >= 0.1])
                record(f"{name}@{size}", dets, times)

    for size in filter(None, args.rfdetr.split(",")):
        import rfdetr
        model = getattr(rfdetr, f"RFDETR{size.capitalize()}")()
        dets, times = [], []
        for img in images:
            t = time.perf_counter()
            d = model.predict(np.ascontiguousarray(img[..., ::-1]), threshold=0.05)  # RF-DETR wants RGB
            times.append(time.perf_counter() - t)
            keep = d.class_id == RFDETR_BALL if len(d) else np.zeros(0, bool)
            xy = d.xyxy[keep] if len(d) else np.zeros((0, 4))
            c = np.c_[(xy[:, 0] + xy[:, 2]) / 2, (xy[:, 1] + xy[:, 3]) / 2, d.confidence[keep] if len(d) else []]
            dets.append(c[c[:, 2] >= 0.1])
        record(f"rfdetr-{size}", dets, times)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    json.dump(results, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
