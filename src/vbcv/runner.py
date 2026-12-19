"""Run rules over a clip: labels file or video in, one timeline of calls out.

    vbcv-run --labels examples/labels_example.csv --court examples/court_example.json \\
             --rules center_line,ball_in_out --out outputs/calls.csv
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import Any, Iterable, Iterator

from vbcv.build import build_state
from vbcv.court import Court
from vbcv.detections import Detector, read_labels_csv
from vbcv.rules import RULES
from vbcv.rules.base import Rule
from vbcv.state import Call, FrameState


def run(states: Iterable[FrameState], rules: list[Rule]) -> list[Call]:
    """Feed every frame to every rule, in order. Returns all calls, sorted by frame."""
    for r in rules:
        r.reset()
    calls: list[Call] = []
    for state in states:
        for r in rules:
            calls.extend(r.update(state))
    return sorted(calls, key=lambda c: (c.frame, c.rule))


def states_from_labels(path: str | Path, court: Court | None, fps: float = 30.0) -> Iterator[FrameState]:
    dets, times, events = read_labels_csv(path)
    for frame in sorted(dets):
        yield build_state(frame, times.get(frame, frame / fps), dets[frame], court, extra=events.get(frame))


def states_from_video(path: str | Path, detector: Detector, court: Court | None, tracker: Any = None,
                      stride: int = 1) -> Iterator[FrameState]:
    """Run a live detector over a video (needs ``opencv-python`` and usually ``supervision``).

    ``tracker`` is anything with ``update_with_detections(dets)``, e.g. ``sv.ByteTrack()``.
    """
    import cv2

    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frame = 0
    try:
        while True:
            ok, image = cap.read()
            if not ok:
                break
            if frame % stride == 0:
                dets = detector(image)
                if tracker is not None:
                    dets = tracker.update_with_detections(dets)
                yield build_state(frame, frame / fps, dets, court)
            frame += 1
    finally:
        cap.release()


def write_calls(calls: list[Call], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [c.as_row() for c in calls]
    fields = ["rule", "frame", "time_s", "verdict", "confidence"]
    fields += sorted({k for r in rows for k in r} - set(fields))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run volleyball rules over a labeled clip.")
    ap.add_argument("--labels", required=True, help="labels CSV (see vbcv.detections.read_labels_csv)")
    ap.add_argument("--court", help="court corners JSON (see vbcv.court.Court.from_json)")
    ap.add_argument("--rules", default=",".join(RULES), help=f"comma-separated, from: {', '.join(RULES)}")
    ap.add_argument("--fps", type=float, default=30.0, help="used when the CSV has no time_s")
    ap.add_argument("--out", help="write calls to this CSV; otherwise print them")
    args = ap.parse_args(argv)

    unknown = [n for n in args.rules.split(",") if n not in RULES]
    if unknown:
        ap.error(f"unknown rules: {unknown}")
    rules = [RULES[n]() for n in args.rules.split(",")]
    court = Court.from_json(args.court) if args.court else None
    calls = run(states_from_labels(args.labels, court, args.fps), rules)
    if args.out:
        write_calls(calls, args.out)
        print(f"{len(calls)} calls -> {args.out}")
    else:
        for c in calls:
            print(c.as_row())
    return 0


if __name__ == "__main__":
    sys.exit(main())
