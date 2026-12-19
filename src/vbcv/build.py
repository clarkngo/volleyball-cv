"""Turn one frame's detections into the shared :class:`FrameState`."""

from __future__ import annotations

from typing import Any, Iterable

from vbcv.court import LENGTH_M, WIDTH_M, Court
from vbcv.detections import class_names
from vbcv.state import Ball, FrameState, Player

# Names different models use for the same thing (COCO calls the ball "sports ball").
PLAYER_CLASSES = frozenset({"player", "person"})
BALL_CLASSES = frozenset({"ball", "sports ball", "volleyball"})


def build_state(
    frame: int,
    time_s: float,
    dets: Any,
    court: Court | None = None,
    *,
    names: dict[int, str] | None = None,
    player_classes: Iterable[str] = PLAYER_CLASSES,
    ball_classes: Iterable[str] = BALL_CLASSES,
    extra: dict[str, Any] | None = None,
    court_margin_m: float | None = None,
) -> FrameState:
    """Build a frame state from any ``sv.Detections``-like object.

    Players' feet are the bottom-centre of their boxes, mapped to court metres if a court
    is given. The ball keeps only its pixel position unless it is marked ``on_floor``,
    because the floor homography is wrong for a ball in the air.

    ``court_margin_m`` (needs a court): drop people whose feet are more than this far
    outside the court lines, e.g. referees, line judges, benches and fans.
    """
    player_classes, ball_classes = set(player_classes), set(ball_classes)
    labels = class_names(dets, names) if len(dets) else []
    tracker = getattr(dets, "tracker_id", None)
    data = getattr(dets, "data", None) or {}
    on_floor_col = data.get("on_floor")

    players: list[Player] = []
    candidates: list[tuple[float, float, float]] = []
    best_ball: tuple[float, Ball] | None = None
    for i, label in enumerate(labels):
        x1, y1, x2, y2 = (float(v) for v in dets.xyxy[i])
        score = float(dets.confidence[i]) if getattr(dets, "confidence", None) is not None else 1.0
        if label in player_classes:
            tid = None if tracker is None or int(tracker[i]) < 0 else int(tracker[i])
            feet_px = ((x1 + x2) / 2, y2)
            feet_m = court.to_court(feet_px) if court else None
            if feet_m is not None and court_margin_m is not None and not on_court(feet_m, court_margin_m):
                continue
            players.append(Player(track_id=tid, box_px=(x1, y1, x2, y2), feet_px=feet_px,
                                  feet_m=feet_m, score=score))
        elif label in ball_classes:
            center = ((x1 + x2) / 2, (y1 + y2) / 2)
            candidates.append((center[0], y2, score))
            on_floor = None if on_floor_col is None else on_floor_col[i]
            ball = Ball(center_px=center, score=score, on_floor=on_floor,
                        court_m=court.to_court(center) if (court and on_floor) else None)
            if best_ball is None or score > best_ball[0]:
                best_ball = (score, ball)

    return FrameState(frame=frame, time_s=time_s, players=tuple(players),
                      ball=best_ball[1] if best_ball else None, extra=dict(extra or {}),
                      ball_candidates=tuple(candidates))


def on_court(xy_m: tuple[float, float], margin_m: float = 0.0) -> bool:
    """True if a floor point is inside the court lines, or within ``margin_m`` of them."""
    x, y = xy_m
    return -margin_m <= x <= LENGTH_M + margin_m and -margin_m <= y <= WIDTH_M + margin_m
