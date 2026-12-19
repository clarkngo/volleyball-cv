"""Court geometry and the image -> court homography.

Court frame (metres, FIVB indoor court measured to the outer edges of the lines):

    X: 0 = near end line (camera side) ... 9 = centre line ... 18 = far end line
    Y: 0 = left sideline ... 9 = right sideline

Lines are 5 cm wide and belong to the court ("lines are in").
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

LENGTH_M = 18.0
WIDTH_M = 9.0
CENTER_X_M = 9.0
ATTACK_LINE_FROM_CENTER_M = 3.0
LINE_WIDTH_M = 0.05

# Court corners in the order the calibration file lists image points.
CORNER_NAMES = ("near_left", "near_right", "far_right", "far_left")
CORNERS_M = {
    "near_left": (0.0, 0.0),
    "near_right": (0.0, WIDTH_M),
    "far_right": (LENGTH_M, WIDTH_M),
    "far_left": (LENGTH_M, 0.0),
}
# Every point a court file may name: the corners, plus where the centre line and the
# attack lines meet the sidelines. Any 4 of them (no 3 on one line) fix the mapping, so
# a camera that can't see the far end line can use the centre line instead.
LANDMARKS_M = {
    **CORNERS_M,
    "center_left": (CENTER_X_M, 0.0),
    "center_right": (CENTER_X_M, WIDTH_M),
    "near_attack_left": (CENTER_X_M - ATTACK_LINE_FROM_CENTER_M, 0.0),
    "near_attack_right": (CENTER_X_M - ATTACK_LINE_FROM_CENTER_M, WIDTH_M),
    "far_attack_left": (CENTER_X_M + ATTACK_LINE_FROM_CENTER_M, 0.0),
    "far_attack_right": (CENTER_X_M + ATTACK_LINE_FROM_CENTER_M, WIDTH_M),
}


def _has_three_in_a_line(pts: list[tuple[float, float]]) -> bool:
    from itertools import combinations

    for a, b, c in combinations(pts, 3):
        if abs((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])) < 1e-9:
            return True
    return False


def solve_homography(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """3x3 matrix H with dst ~ H @ src, from 4+ point pairs (direct linear transform)."""
    src = np.asarray(src, dtype=float)
    dst = np.asarray(dst, dtype=float)
    if src.shape != dst.shape or src.shape[0] < 4 or src.shape[1] != 2:
        raise ValueError("need at least 4 matching (x, y) point pairs")
    rows = []
    for (x, y), (u, v) in zip(src, dst):
        rows.append([-x, -y, -1, 0, 0, 0, u * x, u * y, u])
        rows.append([0, 0, 0, -x, -y, -1, v * x, v * y, v])
    _, _, vt = np.linalg.svd(np.asarray(rows))
    h = vt[-1].reshape(3, 3)
    return h / h[2, 2]


def apply_homography(h: np.ndarray, pts: np.ndarray) -> np.ndarray:
    pts = np.atleast_2d(np.asarray(pts, dtype=float))
    homog = np.c_[pts, np.ones(len(pts))] @ h.T
    return homog[:, :2] / homog[:, 2:3]


@dataclass
class Court:
    """Maps floor pixels to court metres for one fixed camera position.

    ``image_corners_px`` maps landmark names (see :data:`LANDMARKS_M`) to pixels. Usually
    the 4 corners; any 4 or more landmarks work as long as no 3 of 4 are on one line.
    Points may lie outside the image (e.g. a corner just off-screen, found by extending
    the lines).
    """

    image_corners_px: dict[str, tuple[float, float]]

    def __post_init__(self) -> None:
        unknown = [n for n in self.image_corners_px if n not in LANDMARKS_M]
        if unknown:
            raise ValueError(f"unknown court points {unknown}; use: {', '.join(LANDMARKS_M)}")
        names = list(self.image_corners_px)
        if len(names) < 4:
            missing = [n for n in CORNER_NAMES if n not in self.image_corners_px]
            raise ValueError(f"need 4 court points, got {len(names)} (missing court corners: {missing})")
        court_pts = [LANDMARKS_M[n] for n in names]
        if len(names) == 4 and _has_three_in_a_line(court_pts):
            raise ValueError(f"3 of these court points are on one line: {names}; pick another")
        src = np.array([self.image_corners_px[n] for n in names], dtype=float)
        dst = np.array(court_pts, dtype=float)
        self.to_court_h = solve_homography(src, dst)
        self.to_image_h = solve_homography(dst, src)

    @classmethod
    def from_json(cls, path: str | Path) -> "Court":
        """Load ``{"image_corners_px": {"near_left": [x, y], ...}}`` (or the dict on its own)."""
        data = json.loads(Path(path).read_text())
        points = data.get("image_corners_px", data.get("image_points_px", data))
        return cls({k: tuple(v) for k, v in points.items() if k in LANDMARKS_M})

    def to_court(self, xy_px: tuple[float, float]) -> tuple[float, float]:
        """Pixel on the floor -> court metres. Only valid for points on the floor."""
        x, y = apply_homography(self.to_court_h, [xy_px])[0]
        return float(x), float(y)

    def to_image(self, xy_m: tuple[float, float]) -> tuple[float, float]:
        x, y = apply_homography(self.to_image_h, [xy_m])[0]
        return float(x), float(y)

    def metres_per_pixel(self, xy_px: tuple[float, float]) -> float:
        """Floor distance covered by one pixel at this spot: larger far from the camera."""
        x0, y0 = self.to_court(xy_px)
        x1, y1 = self.to_court((xy_px[0] + 1, xy_px[1]))
        x2, y2 = self.to_court((xy_px[0], xy_px[1] + 1))
        return float(max(np.hypot(x1 - x0, y1 - y0), np.hypot(x2 - x0, y2 - y0)))


def is_in(xy_m: tuple[float, float]) -> bool:
    """FIVB 8.3: a ball touching the court, boundary lines included, is in."""
    x, y = xy_m
    return 0.0 <= x <= LENGTH_M and 0.0 <= y <= WIDTH_M


def side_of(xy_m: tuple[float, float]) -> str:
    return "near" if xy_m[0] < CENTER_X_M else "far"
