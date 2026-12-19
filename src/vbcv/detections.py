"""Detections from any source, in one format.

The format is supervision's ``sv.Detections``: arrays ``xyxy`` (N x 4), ``confidence`` (N),
``class_id`` (N), ``tracker_id`` (N or None) and ``data["class_name"]`` (N). Anything with
those attributes works with :func:`vbcv.build.build_state`, so:

- with supervision installed, use ``sv.Detections`` from any model it supports
  (``from_ultralytics``, ``from_transformers``, RF-DETR returns it directly) and its trackers;
- without it, :class:`Dets` below has the same attributes, so the core and the tests run on
  numpy alone.

Adapters here:
- :func:`read_labels_csv`: hand labels or exported model output, so rules can be written and
  tested before any model is good enough.
- :func:`ball_point`: a single ball position (e.g. from TrackNet) as a tiny box.
- :func:`ultralytics_detector`, :func:`callable_detector`: live models (optional installs).
"""

from __future__ import annotations

import csv
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np

BALL_HALF_SIZE_PX = 4.0  # half-size of the box drawn around a point-only ball position


@dataclass
class Dets:
    """Minimal stand-in for ``sv.Detections`` (same attribute names)."""

    xyxy: np.ndarray
    confidence: np.ndarray
    class_id: np.ndarray
    tracker_id: np.ndarray | None = None
    data: dict[str, Any] = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.xyxy)

    def __getitem__(self, index) -> "Dets":
        """Boolean mask or index array, like ``sv.Detections``."""
        index = np.asarray(index)
        return Dets(self.xyxy[index], self.confidence[index], self.class_id[index],
                    None if self.tracker_id is None else self.tracker_id[index],
                    {k: np.asarray(v)[index] for k, v in self.data.items()})

    @classmethod
    def empty(cls) -> "Dets":
        return cls(np.zeros((0, 4)), np.zeros(0), np.zeros(0, dtype=int), None, {"class_name": np.array([], dtype=object)})

    @classmethod
    def from_rows(cls, rows: list[dict[str, Any]]) -> "Dets":
        if not rows:
            return cls.empty()
        names = sorted({r["class_name"] for r in rows})
        ids = {n: i for i, n in enumerate(names)}
        tracker = [r.get("track_id") for r in rows]
        extra = {k: np.array([r.get(k) for r in rows], dtype=object) for k in ("on_floor",)}
        return cls(
            xyxy=np.array([r["xyxy"] for r in rows], dtype=float),
            confidence=np.array([r.get("score", 1.0) for r in rows], dtype=float),
            class_id=np.array([ids[r["class_name"]] for r in rows], dtype=int),
            tracker_id=None if all(t is None for t in tracker) else np.array([-1 if t is None else t for t in tracker]),
            data={"class_name": np.array([r["class_name"] for r in rows], dtype=object), **extra},
        )


def class_names(dets: Any, names: dict[int, str] | None = None) -> list[str]:
    """Class name of each detection, from ``data["class_name"]`` or a class_id -> name map."""
    data = getattr(dets, "data", None) or {}
    if "class_name" in data:
        return [str(n) for n in data["class_name"]]
    if names is None:
        raise ValueError("detections have no class_name; pass names={class_id: name}")
    return [names[int(i)] for i in dets.class_id]


def to_supervision(dets: Dets):
    """Convert to a real ``sv.Detections`` (needs ``pip install supervision``)."""
    import supervision as sv

    return sv.Detections(xyxy=dets.xyxy, confidence=dets.confidence, class_id=dets.class_id,
                         tracker_id=dets.tracker_id, data=dict(dets.data))


def ball_point(x: float, y: float, score: float = 1.0, half_size: float = BALL_HALF_SIZE_PX) -> Dets:
    """A point-only ball position (TrackNet's output) as a one-row detection."""
    return Dets.from_rows([{"class_name": "ball", "score": score,
                            "xyxy": (x - half_size, y - half_size, x + half_size, y + half_size)}])


def _num(v: str | None) -> float | None:
    return None if v is None or v.strip() == "" else float(v)


def read_labels_csv(path: str | Path) -> tuple[dict[int, Dets], dict[int, float], dict[int, dict[str, Any]]]:
    """Read per-frame labels.

    Columns: ``frame, time_s, class, x1, y1, x2, y2, track_id, score, on_floor, event``.
    Only ``frame``, ``class`` and either a box (x1..y2) or a point (x1, y1) are required.
    A row with ``class`` empty and ``event`` set (e.g. ``serve``) marks a frame-level event.

    Returns ``(detections_by_frame, time_by_frame, events_by_frame)``.
    """
    rows_by_frame: dict[int, list[dict[str, Any]]] = defaultdict(list)
    times: dict[int, float] = {}
    events: dict[int, dict[str, Any]] = defaultdict(dict)
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            frame = int(r["frame"])
            if (t := _num(r.get("time_s"))) is not None:
                times[frame] = t
            if (ev := (r.get("event") or "").strip()):
                events[frame]["event"] = ev
            cls = (r.get("class") or "").strip()
            if not cls:
                continue
            x1, y1, x2, y2 = (_num(r.get(k)) for k in ("x1", "y1", "x2", "y2"))
            if x1 is None or y1 is None:
                raise ValueError(f"{path}: frame {frame} {cls} has no position")
            if x2 is None or y2 is None:  # a point, e.g. a ball centre
                x1, y1, x2, y2 = x1 - BALL_HALF_SIZE_PX, y1 - BALL_HALF_SIZE_PX, x1 + BALL_HALF_SIZE_PX, y1 + BALL_HALF_SIZE_PX
            tid = _num(r.get("track_id"))
            on_floor = (r.get("on_floor") or "").strip().lower()
            rows_by_frame[frame].append({
                "class_name": cls, "xyxy": (x1, y1, x2, y2),
                "track_id": None if tid is None else int(tid),
                "score": _num(r.get("score")) or 1.0,
                "on_floor": None if on_floor == "" else on_floor in ("1", "true", "yes"),
            })
    frames = sorted(set(rows_by_frame) | set(times) | set(events))
    dets = {fr: Dets.from_rows(rows_by_frame.get(fr, [])) for fr in frames}
    return dets, times, dict(events)


Detector = Callable[[np.ndarray], Any]  # image (H x W x 3) -> sv.Detections-like


def ultralytics_detector(weights: str = "yolo26n.pt", conf: float = 0.25, imgsz: int | None = None) -> Detector:
    """YOLO via Ultralytics (AGPL-3.0; ``pip install ultralytics supervision``).

    ``imgsz``: the size the picture is resized to before detection (Ultralytics' default
    is 640). A bigger size, e.g. 1920 for 1080p video, finds a small ball far more often.
    """
    import supervision as sv
    from ultralytics import YOLO

    model = YOLO(weights)

    def detect(image: np.ndarray):
        kw = {"imgsz": imgsz} if imgsz else {}
        result = model(image, conf=conf, verbose=False, **kw)[0]
        return sv.Detections.from_ultralytics(result)

    return detect


def callable_detector(predict: Callable[[np.ndarray], Any], names: dict[int, str] | None = None) -> Detector:
    """Wrap any model whose predict(image) returns ``sv.Detections`` (e.g. RF-DETR's
    ``model.predict``). Pass ``names`` if its detections carry only class ids."""

    def detect(image: np.ndarray):
        dets = predict(image)
        if names is not None and "class_name" not in (getattr(dets, "data", None) or {}):
            dets.data["class_name"] = np.array([names[int(i)] for i in dets.class_id], dtype=object)
        return dets

    return detect
