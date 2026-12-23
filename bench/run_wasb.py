"""Run the WASB ball tracker (Tarashima et al., BMVC 2023) without an NVIDIA GPU, and score it.

WASB-SBDT's own runner needs CUDA. This file repeats its test-time steps for the
volleyball model: resize to 512x288, ImageNet-normalise, 3 frames in -> 3 heatmaps out
(step 3), sigmoid > 0.5 -> connected blobs -> weighted centre, back to image pixels, then
its online tracker (drop blobs over 300 px from the last ball, keep the highest score).

Setup (neither is in this repo):
    git clone https://github.com/nttcom/WASB-SBDT        # MIT licence; we import its HRNet
    # volleyball weights, wasb_volleyball_best.pth.tar (6 MB): link in WASB-SBDT's MODEL_ZOO.md
    pip install omegaconf

Hand labels (the Volleyball Dataset sample; see score_ball_labels.py):
    python bench/run_wasb.py --code WASB-SBDT/src --weights wasb_volleyball_best.pth.tar \
        labels --frames videos_sample/ --labels volleyball_ball_annotation/
Our clips, against the model-agreement reference from score_models.py:
    python bench/run_wasb.py --code WASB-SBDT/src --weights wasb_volleyball_best.pth.tar \
        clips --refs outputs/bench/refs.pkl --runs outputs/bench/runs --videos videos/

Note: WASB's volleyball model was trained on matches 0-3, 6-8, 10, 12, 13, 15-19, 22-24,
26-28, 30-33, 36, 38-42, 46, 48-54 of that dataset. Hand-label scores on those matches
(the 52.6 MB sample is matches 7 and 10) only show the runner works, not accuracy.
"""
import argparse
import os
import pickle
import sys
import time

import cv2
import numpy as np
import torch

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
CLIPS = {
    "A_elevated": ("rec-gym-elevated-endline-2024-10-24-10s.mp4", 300),
    "B_low_endline": ("rec-gym-low-endline-2026-04-29-10s.mp4", 300),
    "C_sand": ("sand-endline-2023-08-19-5s.mp4", 149),
    "D_corner": ("rec-gym-corner-cam-2026-10-21-8s.mp4", 138),
}


def load_model(code_src, weights, device):
    sys.path.insert(0, code_src)
    from models.hrnet import HRNet
    from omegaconf import OmegaConf
    model = HRNet(OmegaConf.load(os.path.join(code_src, "configs/model/wasb.yaml")))
    ck = torch.load(weights, map_location="cpu", weights_only=True)
    model.load_state_dict(ck["model_state_dict"])
    return model.to(device).eval()


def prep(img_bgr):
    h, w = img_bgr.shape[:2]
    s = 512 / max(w, h)
    M = np.array([[s, 0, 256 - s * w / 2], [0, s, 144 - s * h / 2]], np.float32)
    x = cv2.warpAffine(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB), M, (512, 288), flags=cv2.INTER_LINEAR)
    return ((x.astype(np.float32) / 255 - MEAN) / STD).transpose(2, 0, 1), M


def blobs(hm, thr=0.5):
    if hm.max() <= thr:
        return []
    n, lab = cv2.connectedComponents((hm > thr).astype(np.uint8))
    out = []
    for m in range(1, n):
        ys, xs = np.where(lab == m)
        w = hm[ys, xs]
        out.append((float((xs * w).sum() / w.sum()), float((ys * w).sum() / w.sum()), float(w.sum())))
    return out


@torch.no_grad()
def track(model, images, device, max_disp=300):
    """One continuous shot of BGR frames -> (tracked ball per frame or None, all blobs per frame, ms/frame)."""
    n = len(images)
    starts = list(range(0, n - 2, 3))
    if starts[-1] + 3 < n:
        starts.append(n - 3)
    dets = [None] * n
    t0 = time.perf_counter()
    for st in starts:
        xs, Ms = zip(*(prep(images[st + k]) for k in range(3)))
        hm = torch.sigmoid(model(torch.from_numpy(np.concatenate(xs, 0)[None]).to(device))[0])[0].cpu().numpy()
        for k in range(3):
            Minv = cv2.invertAffineTransform(Ms[k])
            dets[st + k] = [(*(Minv @ np.array([x, y, 1.0])), sc) for x, y, sc in blobs(hm[k])]
    ms = (time.perf_counter() - t0) * 1000 / n
    out, last = [], None
    for d in dets:
        if last is not None:
            d = [b for b in d if np.hypot(b[0] - last[0], b[1] - last[1]) < max_disp]
        best = max(d, key=lambda b: b[2]) if d else None
        out.append(best)
        last = best[:2] if best else None
    return out, dets, ms


def near(d, x, y, r):
    return any(np.hypot(b[0] - x, b[1] - y) <= r for b in d)


def score_labels(model, device, frames_dir, labels_dir):
    for match in sorted(os.listdir(frames_dir)):
        mdir = os.path.join(frames_dir, match)
        if not os.path.isdir(mdir):
            continue
        for seq in sorted(os.listdir(mdir)):
            lp = os.path.join(labels_dir, match, f"{seq}.txt")
            if not os.path.exists(lp):
                continue
            sdir = os.path.join(mdir, seq)
            imgs = [cv2.imread(os.path.join(sdir, f)) for f in sorted(os.listdir(sdir)) if f.endswith(".jpg")]
            lab = np.array([list(map(int, l.split())) for l in open(lp) if l.strip()], float)
            tr, dets, ms = track(model, imgs, device)
            seen = [i for i in range(len(lab)) if lab[i].any()]
            hit = sum(tr[i] is not None and np.hypot(tr[i][0] - lab[i, 0], tr[i][1] - lab[i, 1]) <= 10 for i in seen)
            print(f"{match}/{seq}: ball tracked within 10 px in {hit} of {len(seen)} labelled frames, {1000 / ms:.0f} frames/s")


def score_clips(model, device, refs, runs, videos):
    ref = pickle.load(open(refs, "rb"))["ref_ball"]   # frame -> (x centre, box bottom)
    for clip, (name, n) in CLIPS.items():
        cap = cv2.VideoCapture(os.path.join(videos, name))
        imgs = []
        while len(imgs) < n:
            ok, f = cap.read()
            if not ok:
                break
            imgs.append(f)
        # the reference marks the bottom of the ball box; move WASB's centre down by half a ball
        yolo = pickle.load(open(os.path.join(runs, f"{clip}__yolo11x__1280.pkl"), "rb"))["frames"]
        half = np.median([b[3] - b[1] for r in yolo for b in r["ball"] if b[4] >= 0.3]) / 2
        tr, dets, ms = track(model, imgs, device)
        R = ref[clip]
        found = np.mean([near(dets[f], R[f][0], R[f][1] - half, 20) for f in R])
        print(f"{clip}: ball found in {found * 100:.0f}% of reference frames, {1000 / ms:.0f} frames/s")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--code", required=True, help="WASB-SBDT/src")
    ap.add_argument("--weights", required=True)
    sub = ap.add_subparsers(dest="mode", required=True)
    a = sub.add_parser("labels"); a.add_argument("--frames", required=True); a.add_argument("--labels", required=True)
    b = sub.add_parser("clips"); b.add_argument("--refs", required=True); b.add_argument("--runs", required=True)
    b.add_argument("--videos", default="videos")
    args = ap.parse_args()
    device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(args.code, args.weights, device)
    if args.mode == "labels":
        score_labels(model, device, args.frames, args.labels)
    else:
        score_clips(model, device, args.refs, args.runs, args.videos)


if __name__ == "__main__":
    main()
