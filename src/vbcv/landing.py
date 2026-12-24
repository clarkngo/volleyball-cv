"""Find where the ball touches the floor, from per-frame ball detections.

Two steps:

1. :func:`link_track` joins detections into one moving ball path: from each frame it keeps
   the candidate closest to where the ball was, and drops balls that sit still (spare
   balls in bags, on the floor at the side).
2. :func:`find_bounces` looks for the moment the ball stops going down in the image and
   starts going up. The touch point is where a line through the last few points before
   the bounce meets a line through the first few after it, like the tennis "Cyclops"
   system: you need the motion, not a sharp picture of the contact frame.

The touch point is the bottom of the ball's box (where a ball meets the floor), so it can
be mapped onto the court with :meth:`vbcv.court.Court.to_court`.

A turn in the ball's path is also what a set, a pass or a block looks like. With player
boxes, :func:`player_touch` sorts those out: a turn inside a player's box, above their
feet, is a player touch, not the floor.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Iterable

import numpy as np

if TYPE_CHECKING:
    from vbcv.court import Court
    from vbcv.state import FrameState


@dataclass(frozen=True)
class BallPoint:
    frame: int
    x: float        # centre x, pixels
    bottom: float   # bottom of the box, pixels (the part that touches the floor)
    score: float = 1.0


@dataclass(frozen=True)
class Bounce:
    frame: int                       # frame closest to the touch
    touch_px: tuple[float, float]    # estimated touch point (x, bottom), pixels
    drop_px: float                   # how far the ball came down before the bounce
    rise_px: float                   # how far it went back up after


def drop_static(points: Iterable[BallPoint], min_frames: int = 6, still_px: float = 3.0) -> list[BallPoint]:
    """Remove detections that stay in the same spot for ``min_frames`` or more frames."""
    pts = list(points)
    keys = [(round(p.x / still_px), round(p.bottom / still_px)) for p in pts]
    counts: dict[tuple[int, int], int] = {}
    for k in keys:
        counts[k] = counts.get(k, 0) + 1
    return [p for p, k in zip(pts, keys) if counts[k] < min_frames]


def link_track(points: Iterable[BallPoint], max_jump_px: float = 80.0, max_gap: int = 4,
               min_score: float = 0.1, resume_px: float | None = 120.0) -> list[list[BallPoint]]:
    """Join candidates into continuous paths. Returns paths of at least 5 points, by start frame.

    A path stays open for ``max_gap`` frames without a point, so a ball that blinks out (blur
    as it hits the floor) is picked up again even if a wrong candidate showed up meanwhile.
    Each frame, every open path takes its nearest candidate within ``max_jump_px`` per frame
    of gap; a new path starts, from the top-scoring candidate, only when no open path took one.
    When a path picks its ball up again after a gap, paths begun during the gap are dropped,
    so a wrong object seen while the ball was missing doesn't get a path of its own. After a
    gap the reach is capped at ``resume_px``: a ball that blinked out at the floor has moved
    little, and a longer reach lets a path wander between wrong candidates.
    """
    by_frame: dict[int, list[BallPoint]] = {}
    for p in drop_static(p for p in points if p.score >= min_score):
        by_frame.setdefault(p.frame, []).append(p)
    done: list[list[BallPoint]] = []
    open_paths: list[list[BallPoint]] = []
    for f in sorted(by_frame):
        still = []
        for path in open_paths:
            (still if f - path[-1].frame <= max_gap else done).append(path)
        open_paths = still
        cands = by_frame[f]
        pairs = []
        for i, path in enumerate(open_paths):
            last = path[-1]
            reach = max_jump_px * (f - last.frame)
            if resume_px is not None and f - last.frame > 1:
                reach = min(reach, resume_px)
            for j, c in enumerate(cands):
                d = float(np.hypot(c.x - last.x, c.bottom - last.bottom))
                if d <= reach:
                    pairs.append((d, i, j))
        used_paths: set[int] = set()
        used_cands: set[int] = set()
        gap_from = None  # an older path came back after a gap: drop paths begun during it
        for d, i, j in sorted(pairs):
            if i not in used_paths and j not in used_cands:
                path = open_paths[i]
                if f - path[-1].frame > 1:
                    g = path[-1].frame
                    gap_from = g if gap_from is None else min(gap_from, g)
                path.append(cands[j]); used_paths.add(i); used_cands.add(j)
        if gap_from is not None:
            open_paths = [p for p in open_paths if p[0].frame <= gap_from]
        if not used_paths:
            open_paths.append([max(cands, key=lambda p: p.score)])
    done += open_paths
    return sorted((p for p in done if len(p) >= 5), key=lambda p: p[0].frame)


def _line_through(pts: list[BallPoint]) -> tuple[np.ndarray, np.ndarray]:
    """Least-squares x(t) and y(t) lines, as (slope, intercept) pairs."""
    t = np.array([p.frame for p in pts], float)
    return np.polyfit(t, [p.x for p in pts], 1), np.polyfit(t, [p.bottom for p in pts], 1)


def _median_speed(seg: list[BallPoint]) -> float:
    steps = [np.hypot(b.x - a.x, b.bottom - a.bottom) / max(b.frame - a.frame, 1) for a, b in zip(seg, seg[1:])]
    return float(np.median(steps)) if steps else 0.0


def find_bounces(path: list[BallPoint], min_drop_px: float = 25.0, min_rise_px: float = 10.0,
                 fit: int = 4, min_speed_px: float = 8.0) -> list[Bounce]:
    """Bounces in one path: the bottom goes down (y grows) by ``min_drop_px``, then up.

    ``min_speed_px``: the median speed, in pixels per frame, over 6 frames each side of the
    turn. A ball in play moves; a wrong candidate (a light, a bag, something at the edge of
    the picture) that the path drifts onto barely does. On our 1080p clips every real floor
    bounce moved 11 px per frame or more. 0 turns the check off.
    """
    out: list[Bounce] = []
    ys = [p.bottom for p in path]
    for i in range(1, len(path) - 1):
        if not (ys[i] >= ys[i - 1] and ys[i] > ys[i + 1]):
            continue
        before, after = path[max(0, i - fit):i + 1], path[i:i + 1 + fit]
        drop = ys[i] - min(p.bottom for p in before)
        rise = ys[i] - min(p.bottom for p in after)
        if drop < min_drop_px or rise < min_rise_px:
            continue
        if min_speed_px and _median_speed(path[max(0, i - 6):i + 7]) < min_speed_px:
            continue
        # the lowest point may be just before or just after the real touch: fit both lines
        # without it, unless that leaves too few points
        b_fit = before[:-1] if len(before) > 2 else before
        a_fit = after[1:] if len(after) > 2 else after
        (bx, by), (ax, ay) = _line_through(b_fit), _line_through(a_fit)
        # where the falling and rising y(t) lines meet
        t = (ay[1] - by[1]) / (by[0] - ay[0]) if by[0] != ay[0] else path[i].frame
        t = float(np.clip(t, before[0].frame, after[-1].frame))
        x = float(np.polyval(bx if t <= path[i].frame else ax, t))
        y = float(np.polyval(by, t))
        out.append(Bounce(frame=int(round(t)), touch_px=(x, y), drop_px=float(drop), rise_px=float(rise)))
    return out


def bounces(points: Iterable[BallPoint], max_gap: int = 4, **kw) -> list[Bounce]:
    """All bounces from raw per-frame candidates."""
    return [b for path in link_track(points, max_gap=max_gap) for b in find_bounces(path, **kw)]


def player_touch(b: Bounce, states: list["FrameState"], window: int = 2, feet_share: float = 0.2,
                 margin_share: float = 0.1) -> bool:
    """True if the turn point is at a player's body: inside a player's box (widened by
    ``margin_share`` of its width) in any frame within ``window`` of the turn, and above
    the bottom ``feet_share`` of the box. A ball on the floor next to someone's feet is at
    the bottom of their box, so it still counts as a landing."""
    x, y = b.touch_px
    for s in states:
        if abs(s.frame - b.frame) > window:
            continue
        for p in s.players:
            x1, y1, x2, y2 = p.box_px
            m = margin_share * (x2 - x1)
            if x1 - m <= x <= x2 + m and y1 - m <= y <= y2 - feet_share * (y2 - y1):
                return True
    return False


def mark_landings(states: list["FrameState"], court: "Court | None" = None,
                  every: int = 1, skip_touches: bool = True) -> tuple[list["FrameState"], list[Bounce]]:
    """Find bounces in a whole clip and mark them on its frame states.

    Reads every frame's ``ball_candidates``; on the frame nearest each bounce, sets the
    ball to the touch point with ``on_floor=True`` and, with a court, its court position.
    Rules such as ``ball_in_out`` then judge those frames. ``every``: the clip was read
    every Nth frame, so allow longer gaps between detections.

    Needs the whole clip first (a bounce is only clear once the ball goes back up), so a
    video run detects everything, then marks landings, then runs the rules.

    ``skip_touches``: turns at a player's body (:func:`player_touch`) are not landings.
    They are recorded on their frame as ``extra["player_touch_px"]`` instead, and left
    out of the returned list.
    """
    from vbcv.state import Ball

    points = [BallPoint(s.frame, x, bottom, score) for s in states for x, bottom, score in s.ball_candidates]
    found = bounces(points, max_gap=4 * every)
    out = list(states)
    if not out:
        return out, found
    frames = np.array([s.frame for s in out])
    landings = []
    for b in found:
        i = int(np.argmin(np.abs(frames - b.frame)))
        if skip_touches and player_touch(b, out, window=2 * every):
            out[i] = replace(out[i], extra={**out[i].extra, "player_touch_px": b.touch_px})
            continue
        landings.append(b)
        old = out[i].ball
        ball = Ball(center_px=b.touch_px, score=old.score if old else 1.0, on_floor=True,
                    court_m=court.to_court(b.touch_px) if court else None)
        out[i] = replace(out[i], ball=ball, extra={**out[i].extra, "landing_px": b.touch_px})
    return out, landings
