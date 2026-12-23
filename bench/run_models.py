"""Run YOLO models over the four test clips; save every person/ball detection (and pose keypoints).

    python bench/run_models.py --out outputs/bench --weights weights/ --videos videos/
    python bench/score_models.py outputs/bench/runs

Saves <out>/runs/<clip>__<model>__<imgsz>.pkl with per-frame detections and timing.
Weights are fetched by Ultralytics on first use if they aren't in --weights.
The clips are cut from Clark's highlights videos (see videos/README.md); only the corner
clip is in git. Uses the Apple GPU ("mps") if there is one, else CUDA, else the CPU.
"""
import os, pickle, sys, time

import cv2
import numpy as np
from ultralytics import YOLO

import argparse
import torch

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="outputs/bench")
ap.add_argument("--weights", default="weights")
ap.add_argument("--videos", default="videos")
args = ap.parse_args()
OUT, W, V = f"{args.out}/runs", args.weights, args.videos
DEVICE = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
CLIPS = {
    "A_elevated": (f"{V}/rec-gym-elevated-endline-2024-10-24-10s.mp4", None),
    "B_low_endline": (f"{V}/rec-gym-low-endline-2026-04-29-10s.mp4", None),
    "C_sand": (f"{V}/sand-endline-2023-08-19-5s.mp4", None),
    "D_corner": (f"{V}/rec-gym-corner-cam-2026-10-21-8s.mp4", 138),   # first shot only
}
DET = ["yolo11n", "yolo11s", "yolo11m", "yolo11l", "yolo11x", "yolo26n", "yolo26s", "yolo26m"]
POSE = ["yolo11n-pose", "yolo11s-pose", "yolo11m-pose"]
SIZES = [640, 1280]


def frames(path, limit):
    cap = cv2.VideoCapture(path)
    i = 0
    while limit is None or i < limit:
        ok, f = cap.read()
        if not ok:
            break
        yield f
        i += 1


def run(model_name, imgsz):
    path = f"{W}/{model_name}.pt"
    model = YOLO(path if os.path.exists(path) else f"{model_name}.pt")
    pose = model_name.endswith("pose")
    for clip, (path, limit) in CLIPS.items():
        out = f"{OUT}/{clip}__{model_name}__{imgsz}.pkl"
        if os.path.exists(out):
            continue
        per, times = [], []
        for k, img in enumerate(frames(path, limit)):
            t0 = time.perf_counter()
            r = model(img, imgsz=imgsz, conf=0.05, verbose=False, device=DEVICE,
                      classes=[0] if pose else [0, 32])[0]
            dt = time.perf_counter() - t0
            if k >= 3:  # skip warm-up frames
                times.append(dt)
            b = r.boxes
            xyxy, conf, cls = b.xyxy.cpu().numpy(), b.conf.cpu().numpy(), b.cls.cpu().numpy().astype(int)
            rec = {"person": np.c_[xyxy[cls == 0], conf[cls == 0]], "ball": np.c_[xyxy[cls == 32], conf[cls == 32]]}
            if pose and r.keypoints is not None and len(b):
                rec["kpts"] = r.keypoints.data.cpu().numpy()  # (n, 17, 3)
            per.append(rec)
        pickle.dump({"frames": per, "ms": 1000 * float(np.median(times)), "n": len(per)}, open(out, "wb"))
        print(f"{clip:14s} {model_name:13s} {imgsz:5d}  {len(per)} frames  {1000*np.median(times):6.1f} ms/frame", flush=True)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    for m in DET + POSE:
        for s in SIZES:
            run(m, s)
    print("DONE", flush=True)
