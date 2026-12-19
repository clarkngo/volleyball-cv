"""The shared per-frame format every rule reads.

Coordinates:
- ``*_px`` values are pixels in the video frame (x right, y down).
- ``*_m`` values are court metres (see :mod:`vbcv.court`): X runs 0 -> 18 from the
  near end line to the far end line, Y runs 0 -> 9 from the left sideline to the right.
  The centre line (under the net) is X = 9.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

Point = tuple[float, float]
Box = tuple[float, float, float, float]  # x1, y1, x2, y2 in pixels


@dataclass(frozen=True)
class Player:
    track_id: int | None
    box_px: Box
    feet_px: Point          # bottom-centre of the box: where the player meets the floor
    feet_m: Point | None    # feet mapped onto the court; None if no court calibration
    score: float = 1.0
    side: str | None = None  # "near" (X < 9) or "far"; filled in by rules or labels if known
    name: str | None = None  # set later by jersey recognition / re-identification


@dataclass(frozen=True)
class Ball:
    center_px: Point
    score: float = 1.0
    on_floor: bool | None = None  # True only on the landing frame, if known
    court_m: Point | None = None  # only set when on_floor is True: the homography is valid
                                  # for points on the floor, not for a ball in the air


@dataclass(frozen=True)
class FrameState:
    frame: int
    time_s: float
    players: tuple[Player, ...] = ()
    ball: Ball | None = None
    extra: dict[str, Any] = field(default_factory=dict)  # e.g. {"event": "serve"} from labels
    # every ball the detector saw this frame, as (centre x, box bottom y, score) in pixels;
    # the landing finder (vbcv.landing) needs them all, not just the best one
    ball_candidates: tuple[tuple[float, float, float], ...] = ()


@dataclass(frozen=True)
class Call:
    rule: str
    frame: int
    time_s: float
    verdict: str          # e.g. "fault", "in", "out", "rally_end"
    confidence: float
    evidence: dict[str, Any] = field(default_factory=dict)  # what the rule looked at, for review

    def as_row(self) -> dict[str, Any]:
        return {"rule": self.rule, "frame": self.frame, "time_s": round(self.time_s, 3),
                "verdict": self.verdict, "confidence": round(self.confidence, 3), **self.evidence}
