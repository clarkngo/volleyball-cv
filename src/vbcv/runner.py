"""Run rules over a clip: a labels file or a video in, one timeline of calls out.

    # hand labels
    vbcv-run --labels examples/labels_example.csv --court examples/court_example.json

    # a video, with any detector and ByteTrack tracking
    vbcv-run --video match.mp4 --court court.json --model ultralytics:yolo11n.pt \\
             --start 30 --seconds 10 --out outputs/calls.csv \\
             --tracks-out outputs/tracks.csv --draw outputs/annotated.mp4

    # add a bigger model at full resolution just for the ball, for in/out calls
    vbcv-run --video match.mp4 --court court.json --ball-model ultralytics:yolo11m.pt --ball-imgsz 1920
    vbcv-run --video match.mp4 --court court.json --ball-model wasb:wasb_volleyball_best.pth.tar

A video run has three steps: detect and track every frame; find where the ball lands
(vbcv.landing, over the whole clip); run the rules on the result.
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path
from typing import Any, Iterable, Iterator

import numpy as np

from vbcv.build import BALL_CLASSES, PLAYER_CLASSES, build_state
from vbcv.court import Court
from vbcv.detections import Detector, Dets, class_names, read_labels_csv, to_supervision
from vbcv.rules import RULES
from vbcv.rules.base import Rule
from vbcv.state import Call, FrameState

DEFAULT_MODEL = "ultralytics:yolo11n.pt"
DEFAULT_COURT_MARGIN_M = 1.0
LABEL_COLUMNS = ["frame", "time_s", "class", "x1", "y1", "x2", "y2", "track_id", "score", "on_floor", "event"]


def run(states: Iterable[FrameState], rules: list[Rule]) -> list[Call]:
    """Feed every frame to every rule, in order. Returns all calls, sorted by frame."""
    for r in rules:
        r.reset()
    calls: list[Call] = []
    for state in states:
        for r in rules:
            calls.extend(r.update(state))
    return sorted(calls, key=lambda c: (c.frame, c.rule))


def states_from_labels(path: str | Path, court: Court | None, fps: float = 30.0,
                       court_margin_m: float | None = None) -> Iterator[FrameState]:
    dets, times, events = read_labels_csv(path)
    for frame in sorted(dets):
        yield build_state(frame, times.get(frame, frame / fps), dets[frame], court,
                          extra=events.get(frame), court_margin_m=court_margin_m)


# ---------------------------------------------------------------- video

class _Tracker:
    """One interface over tracker versions: ``tracker.update(dets) -> dets with tracker_id``."""

    def __init__(self, impl: Any, method: str):
        self.impl, self._update = impl, getattr(impl, method)

    def update(self, dets: Any) -> Any:
        return self._update(dets)


def make_tracker(kind: str = "bytetrack", fps: float = 30.0, activation: float = 0.25) -> _Tracker | None:
    """``"bytetrack"`` -> ByteTrack; ``"none"`` -> no tracking.

    Uses Roboflow's ``trackers`` package (Apache 2.0; ``pip install trackers``), or
    ``sv.ByteTrack`` from supervision versions that still include it (before 0.27 or so).
    """
    if kind == "none":
        return None
    if kind != "bytetrack":
        raise ValueError(f"unknown tracker {kind!r}; use bytetrack or none")
    try:
        from trackers import ByteTrackTracker

        return _Tracker(ByteTrackTracker(frame_rate=fps, track_activation_threshold=activation), "update")
    except ImportError:
        pass
    import supervision as sv

    if not hasattr(sv, "ByteTrack"):
        raise SystemExit("ByteTrack needs: pip install trackers  (or --tracker none)")
    return _Tracker(sv.ByteTrack(frame_rate=max(1, int(round(fps))), track_activation_threshold=activation),
                    "update_with_detections")


def video_fps(path: str | Path) -> float:
    import cv2

    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cap.release()
    return fps


def iter_video(path: str | Path, start_s: float = 0.0, seconds: float | None = None,
               every: int = 1) -> Iterator[tuple[int, float, np.ndarray]]:
    """Yield (frame_number, time_s, image) from a video file (needs OpenCV)."""
    import cv2

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise SystemExit(f"cannot open video: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    first = int(round(start_s * fps))
    last = None if seconds is None else first + int(round(seconds * fps))
    if first:
        cap.set(cv2.CAP_PROP_POS_FRAMES, first)
    frame = first
    try:
        while last is None or frame < last:
            ok, image = cap.read()
            if not ok:
                break
            if (frame - first) % every == 0:
                yield frame, frame / fps, image
            frame += 1
    finally:
        cap.release()


def select(dets: Any, keep: Iterable[str]) -> Any:
    """Only the detections whose class name is in ``keep``."""
    if not len(dets):
        return dets
    keep = set(keep)
    return dets[np.array([c in keep for c in class_names(dets)], dtype=bool)]


def merge(a: Any, b: Any) -> Any:
    """Join two ``sv.Detections``; untracked ones (the ball) get tracker id -1."""
    if not len(b):
        return a
    if not len(a):
        return b
    import supervision as sv

    for d, other in ((a, b), (b, a)):
        if getattr(d, "metadata", None):
            d.metadata = {}  # per-model extras (RF-DETR's image size); supervision needs matching keys
        if d.tracker_id is None:
            d.tracker_id = np.full(len(d), -1)
        for k in set(other.data) - set(d.data):  # e.g. point-only balls carry "on_floor", YOLO's people don't
            shape = (len(d),) + np.shape(other.data[k])[1:]  # RF-DETR's "source_shape" has 2 numbers per box
            d.data[k] = np.full(shape, None, dtype=object)
    return sv.Detections.merge([a, b])


def detect_and_track(detector: Detector, tracker: Any, image: np.ndarray,
                     ball_detector: Detector | None = None) -> Any:
    """Run the detector, keep people and balls, and give people track ids.

    Only people go through the tracker: a ball is small and fast, and needs its own
    tracker (e.g. TrackNet) rather than one made for walking people.

    ``ball_detector``: a second model used only for the ball (e.g. a bigger YOLO at full
    resolution); the main model's balls are then ignored.
    """
    if ball_detector is None:
        dets = select(detector(image), PLAYER_CLASSES | BALL_CLASSES)
    else:
        people, balls = select(detector(image), PLAYER_CLASSES), select(ball_detector(image), BALL_CLASSES)
        if isinstance(people, Dets):
            people = to_supervision(people)
        if isinstance(balls, Dets):
            balls = to_supervision(balls)
        dets = merge(people, balls)
    if tracker is None:
        return dets
    if isinstance(dets, Dets):  # trackers need real sv.Detections
        dets = to_supervision(dets)
    people = tracker.update(select(dets, PLAYER_CLASSES))
    return merge(people, select(dets, BALL_CLASSES))


def frames_from_video(path: str | Path, detector: Detector, court: Court | None, tracker: Any = None,
                      start_s: float = 0.0, seconds: float | None = None, every: int = 1,
                      court_margin_m: float | None = DEFAULT_COURT_MARGIN_M,
                      ball_detector: Detector | None = None,
                      ) -> Iterator[tuple[np.ndarray, FrameState]]:
    """Yield (image, frame state) for each processed frame of a video."""
    for frame, t, image in iter_video(path, start_s, seconds, every):
        dets = detect_and_track(detector, tracker, image, ball_detector)
        yield image, build_state(frame, t, dets, court, court_margin_m=court_margin_m)


def states_from_video(*args: Any, **kwargs: Any) -> Iterator[FrameState]:
    """Like :func:`frames_from_video`, without the images: plugs straight into :func:`run`."""
    for _, state in frames_from_video(*args, **kwargs):
        yield state


# ---------------------------------------------------------------- outputs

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


class TrackWriter:
    """Writes the players and ball the pipeline kept, in the labels CSV format.

    Correct the file by hand and feed it back with ``--labels``: model output becomes a
    head start on ground truth.
    """

    def __init__(self, path: str | Path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._f = open(path, "w", newline="")
        self._w = csv.DictWriter(self._f, fieldnames=LABEL_COLUMNS)
        self._w.writeheader()

    def write(self, state: FrameState) -> None:
        t = round(state.time_s, 3)
        for p in state.players:
            x1, y1, x2, y2 = (round(v, 1) for v in p.box_px)
            self._w.writerow({"frame": state.frame, "time_s": t, "class": "player", "x1": x1, "y1": y1,
                              "x2": x2, "y2": y2, "track_id": "" if p.track_id is None else p.track_id,
                              "score": round(p.score, 3)})
        if state.ball is not None:
            bx, by = state.ball.center_px
            self._w.writerow({"frame": state.frame, "time_s": t, "class": "ball", "x1": round(bx, 1),
                              "y1": round(by, 1), "score": round(state.ball.score, 3),
                              "on_floor": 1 if state.ball.on_floor else ""})

    def close(self) -> None:
        self._f.close()


class VideoDrawer:
    """Writes an annotated copy of the video: court lines, players, ids, court positions, calls."""

    def __init__(self, path: str | Path, fps: float, court: Court | None, show_calls_s: float = 2.0):
        self.path, self.fps, self.court, self.show_s = Path(path), fps, court, show_calls_s
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._out = None
        self._calls: list[Call] = []

    def write(self, image: np.ndarray, state: FrameState, new_calls: list[Call]) -> None:
        import cv2

        from vbcv.draw import draw_court, draw_state

        if self._out is None:
            h, w = image.shape[:2]
            self._out = cv2.VideoWriter(str(self.path), cv2.VideoWriter_fourcc(*"mp4v"), self.fps, (w, h))
        self._calls = [c for c in self._calls if state.time_s - c.time_s < self.show_s] + new_calls
        img = image.copy()
        if self.court is not None:
            draw_court(img, self.court)
        self._out.write(draw_state(img, state, self._calls))

    def close(self) -> None:
        if self._out is not None:
            self._out.release()


def run_video(args: argparse.Namespace, rules: list[Rule], court: Court | None) -> list[Call]:
    """Three steps: detect and track every frame, find ball landings over the whole clip,
    then run the rules (and draw, re-reading the video, if asked)."""
    from vbcv.landing import mark_landings
    from vbcv.models import load_detector

    fps = video_fps(args.video) / args.every
    detector = load_detector(args.model, conf=args.conf)
    ball_detector = (load_detector(args.ball_model, conf=args.ball_conf, imgsz=args.ball_imgsz)
                     if args.ball_model else None)
    tracker = make_tracker(args.tracker, fps, activation=args.conf)
    if args.ball_model and args.ball_model.startswith("wasb:") and args.every > 1:
        print("warning: WASB looks at 3 consecutive frames; with --every > 1 it sees gaps it wasn't trained on",
              file=sys.stderr)
    margin = None if args.court_margin < 0 else args.court_margin

    # 1. detect and track
    t0 = time.perf_counter()
    states = [s for _, s in frames_from_video(args.video, detector, court, tracker, args.start,
                                              args.seconds, args.every, margin, ball_detector)]
    dt = time.perf_counter() - t0
    print(f"{len(states)} frames in {dt:.1f}s ({len(states) / dt if dt else 0:.1f} frames/s)", file=sys.stderr)

    # 2. ball landings (needs the whole clip: a bounce shows only once the ball goes back up)
    if not args.no_landings:
        states, found = mark_landings(states, court, every=args.every)
        touches = sum("player_touch_px" in s.extra for s in states)
        print(f"{len(found)} ball landings found ({touches} player touches skipped)", file=sys.stderr)

    # 3. rules
    for r in rules:
        r.reset()
    per_frame = [[c for r in rules for c in r.update(s)] for s in states]
    calls = [c for new in per_frame for c in new]

    if args.tracks_out:
        tracks = TrackWriter(args.tracks_out)
        for s in states:
            tracks.write(s)
        tracks.close()
    if args.draw:
        drawer = VideoDrawer(args.draw, fps, court)
        by_frame = {s.frame: (s, new) for s, new in zip(states, per_frame)}
        try:
            for frame, _, image in iter_video(args.video, args.start, args.seconds, args.every):
                if frame in by_frame:
                    drawer.write(image, *by_frame[frame])
        finally:
            drawer.close()
    return sorted(calls, key=lambda c: (c.frame, c.rule))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run volleyball rules over a labeled clip or a video.")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--labels", help="labels CSV (see vbcv.detections.read_labels_csv)")
    src.add_argument("--video", help="video file; needs opencv, supervision and the model's library")
    ap.add_argument("--court", help="court corners JSON (make one with vbcv-court)")
    ap.add_argument("--rules", default=",".join(RULES), help=f"comma-separated, from: {', '.join(RULES)}")
    ap.add_argument("--fps", type=float, default=30.0, help="labels only: used when the CSV has no time_s")
    ap.add_argument("--out", help="write calls to this CSV; otherwise print them")
    v = ap.add_argument_group("video options")
    v.add_argument("--model", default=DEFAULT_MODEL, help=f"family:variant (default {DEFAULT_MODEL})")
    v.add_argument("--conf", type=float, default=0.25, help="detector confidence threshold")
    v.add_argument("--tracker", default="bytetrack", choices=["bytetrack", "none"])
    v.add_argument("--start", type=float, default=0.0, help="start at this many seconds")
    v.add_argument("--seconds", type=float, help="process only this many seconds")
    v.add_argument("--every", type=int, default=1, help="use every Nth frame")
    v.add_argument("--court-margin", type=float, default=DEFAULT_COURT_MARGIN_M,
                   help="drop people more than this many metres outside the court lines (negative = keep all)")
    v.add_argument("--ball-model", help="a second model used only for the ball, e.g. ultralytics:yolo11m.pt, "
                   "or wasb:wasb_volleyball_best.pth.tar (the WASB ball tracker; best from a high camera)")
    v.add_argument("--ball-conf", type=float, default=0.05, help="confidence threshold for --ball-model")
    v.add_argument("--ball-imgsz", type=int, help="input size for --ball-model, e.g. 1920 for 1080p (YOLO only)")
    v.add_argument("--no-landings", action="store_true",
                   help="don't look for ball landings (ball_in_out then has nothing to judge)")
    v.add_argument("--tracks-out", help="write kept players and ball per frame, in the labels CSV format")
    v.add_argument("--draw", help="write an annotated video (.mp4)")
    args = ap.parse_args(argv)

    names = args.rules.split(",")
    unknown = [n for n in names if n not in RULES]
    if unknown:
        ap.error(f"unknown rules: {unknown}")
    rules = [RULES[n]() for n in names]
    court = Court.from_json(args.court) if args.court else None
    if args.video and court is None:
        print("warning: no --court, so no court positions; rules that need them stay silent", file=sys.stderr)

    calls = run_video(args, rules, court) if args.video else run(states_from_labels(args.labels, court, args.fps), rules)
    if args.out:
        write_calls(calls, args.out)
        print(f"{len(calls)} calls -> {args.out}")
    else:
        for c in calls:
            print(c.as_row())
    return 0


if __name__ == "__main__":
    sys.exit(main())
