"""Compare detectors on the same frames: speed, and accuracy against labels.

    python -m vbcv.evaluate --video clip.mp4 --labels clip_labels.csv \\
        --models ultralytics:yolo26n.pt,ultralytics:yolo26s.pt,rfdetr:nano --out outputs/compare.csv

Matching rules (per frame, per class):
- players: a prediction matches a label if their boxes overlap with IoU >= 0.5;
- ball: centres within ``ball_px`` pixels (IoU is too harsh for a ball a few pixels wide).
Each label matches at most one prediction (greedy, best first).
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from vbcv.build import BALL_CLASSES, PLAYER_CLASSES
from vbcv.detections import class_names, read_labels_csv
from vbcv.models import licence_of, load_detector, parse_spec

GROUPS = {"player": PLAYER_CLASSES, "ball": BALL_CLASSES}


def iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pairwise IoU between boxes a (N x 4) and b (M x 4)."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = lambda r: (r[:, 2] - r[:, 0]) * (r[:, 3] - r[:, 1])
    return inter / (area(a)[:, None] + area(b)[None, :] - inter)


def _greedy(score: np.ndarray, ok: np.ndarray, higher_is_better: bool) -> int:
    """Number of one-to-one matches among allowed pairs, best pairs first."""
    pairs = sorted(zip(*np.nonzero(ok)), key=lambda ij: score[ij], reverse=higher_is_better)
    used_p, used_g, n = set(), set(), 0
    for i, j in pairs:
        if i not in used_p and j not in used_g:
            used_p.add(i); used_g.add(j); n += 1
    return n


def match(pred_xyxy: np.ndarray, gt_xyxy: np.ndarray, group: str, iou_min: float = 0.5,
          ball_px: float = 10.0) -> tuple[int, int, int]:
    """(true positives, false positives, false negatives) for one class group in one frame."""
    p, g = np.asarray(pred_xyxy, float).reshape(-1, 4), np.asarray(gt_xyxy, float).reshape(-1, 4)
    if group == "ball":
        pc = (p[:, :2] + p[:, 2:]) / 2; gc = (g[:, :2] + g[:, 2:]) / 2
        d = np.linalg.norm(pc[:, None] - gc[None], axis=2) if len(p) and len(g) else np.zeros((len(p), len(g)))
        tp = _greedy(d, d <= ball_px, higher_is_better=False)
    else:
        m = iou(p, g)
        tp = _greedy(m, m >= iou_min, higher_is_better=True)
    return tp, len(p) - tp, len(g) - tp


def _split(dets: Any) -> dict[str, np.ndarray]:
    labels = class_names(dets) if len(dets) else []
    xyxy = np.asarray(dets.xyxy, float).reshape(-1, 4)
    return {grp: xyxy[[i for i, c in enumerate(labels) if c in names]] for grp, names in GROUPS.items()}


@dataclass
class Score:
    tp: int = 0
    fp: int = 0
    fn: int = 0

    def add(self, t: tuple[int, int, int]) -> None:
        self.tp += t[0]; self.fp += t[1]; self.fn += t[2]

    @property
    def precision(self) -> float | None:
        return self.tp / (self.tp + self.fp) if self.tp + self.fp else None

    @property
    def recall(self) -> float | None:
        return self.tp / (self.tp + self.fn) if self.tp + self.fn else None


def _r(v: float | None) -> float | str:
    return "" if v is None else round(v, 3)


def compare(specs: list[str], frames: list[tuple[int, np.ndarray]], labels: dict[int, Any] | None = None,
            ball_px: float = 10.0, warmup: int = 1, **load_kwargs: Any) -> list[dict[str, Any]]:
    """Run each model on the same frames. One result row per model.

    ``frames`` is a list of (frame_number, image); ``labels`` maps frame_number to labeled
    detections. Timing skips the first ``warmup`` frames (model start-up is slow).
    """
    rows = []
    for spec in specs:
        family, variant = parse_spec(spec)
        detect = load_detector(spec, **load_kwargs)
        scores = {g: Score() for g in GROUPS}
        times = []
        for k, (fr, image) in enumerate(frames):
            t0 = time.perf_counter()
            dets = detect(image)
            if k >= warmup:
                times.append(time.perf_counter() - t0)
            if labels is not None and fr in labels:
                pred, gt = _split(dets), _split(labels[fr])
                for g in GROUPS:
                    scores[g].add(match(pred[g], gt[g], g, ball_px=ball_px))
        ms = 1000 * float(np.mean(times)) if times else None
        row = {"model": spec, "family": family, "variant": variant, "licence": licence_of(spec),
               "frames": len(frames), "ms_per_frame": _r(ms), "fps": _r(1000 / ms if ms else None)}
        for g, s in scores.items():
            row[f"{g}_precision"], row[f"{g}_recall"] = _r(s.precision), _r(s.recall)
        rows.append(row)
    return rows


def read_video(path: str | Path, every: int = 1, limit: int | None = None) -> list[tuple[int, np.ndarray]]:
    import cv2

    cap = cv2.VideoCapture(str(path)); out = []; fr = 0
    while limit is None or len(out) < limit:
        ok, img = cap.read()
        if not ok:
            break
        if fr % every == 0:
            out.append((fr, img))
        fr += 1
    cap.release()
    return out


def print_table(rows: list[dict[str, Any]]) -> None:
    cols = ["model", "licence", "ms_per_frame", "fps", "player_precision", "player_recall", "ball_precision", "ball_recall"]
    widths = [max(len(c), *(len(str(r[c])) for r in rows)) for c in cols]
    print("  ".join(c.ljust(w) for c, w in zip(cols, widths)))
    for r in rows:
        print("  ".join(str(r[c]).ljust(w) for c, w in zip(cols, widths)))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Compare detectors on the same clip.")
    ap.add_argument("--video", required=True)
    ap.add_argument("--models", required=True, help="comma-separated family:variant specs")
    ap.add_argument("--labels", help="labels CSV for the same clip (frame numbers must match)")
    ap.add_argument("--every", type=int, default=1, help="use every Nth frame")
    ap.add_argument("--limit", type=int, help="stop after this many frames")
    ap.add_argument("--ball-px", type=float, default=10.0)
    ap.add_argument("--out", help="write results to this CSV")
    args = ap.parse_args(argv)

    frames = read_video(args.video, args.every, args.limit)
    labels = read_labels_csv(args.labels)[0] if args.labels else None
    rows = compare(args.models.split(","), frames, labels, ball_px=args.ball_px)
    print_table(rows)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        with open(args.out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    return 0


if __name__ == "__main__":
    sys.exit(main())
