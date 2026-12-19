"""Draw the court and frame state on an image, to check calibration and detections by eye.

Needs OpenCV (``pip install opencv-python-headless``).
"""

from __future__ import annotations

import numpy as np

from vbcv.court import ATTACK_LINE_FROM_CENTER_M, CENTER_X_M, LENGTH_M, WIDTH_M, Court
from vbcv.state import FrameState

# Court lines in metres: (start, end).
COURT_LINES_M = [
    ((0, 0), (LENGTH_M, 0)), ((0, WIDTH_M), (LENGTH_M, WIDTH_M)),        # sidelines
    ((0, 0), (0, WIDTH_M)), ((LENGTH_M, 0), (LENGTH_M, WIDTH_M)),        # end lines
    ((CENTER_X_M, 0), (CENTER_X_M, WIDTH_M)),                            # centre line
    ((CENTER_X_M - ATTACK_LINE_FROM_CENTER_M, 0), (CENTER_X_M - ATTACK_LINE_FROM_CENTER_M, WIDTH_M)),
    ((CENTER_X_M + ATTACK_LINE_FROM_CENTER_M, 0), (CENTER_X_M + ATTACK_LINE_FROM_CENTER_M, WIDTH_M)),
]

YELLOW, CYAN, GREEN, GREY, RED = (0, 220, 255), (255, 220, 0), (80, 220, 80), (160, 160, 160), (60, 60, 255)


def _pt(xy: tuple[float, float]) -> tuple[int, int]:
    return int(round(xy[0])), int(round(xy[1]))


def draw_court(image: np.ndarray, court: Court, color=YELLOW, steps: int = 20) -> np.ndarray:
    """Project the court lines onto the image (drawn in short segments, so lens bend shows)."""
    import cv2

    for (x0, y0), (x1, y1) in COURT_LINES_M:
        pts = [court.to_image((x0 + (x1 - x0) * t, y0 + (y1 - y0) * t)) for t in np.linspace(0, 1, steps)]
        cv2.polylines(image, [np.array(pts, np.int32)], False, color, 2, cv2.LINE_AA)
    for name, xy in court.image_corners_px.items():
        cv2.circle(image, _pt(xy), 6, RED, -1)
        cv2.putText(image, name, _pt((xy[0] + 8, xy[1] - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, RED, 1, cv2.LINE_AA)
    return image


def draw_state(image: np.ndarray, state: FrameState, calls: list | None = None) -> np.ndarray:
    import cv2

    for p in state.players:
        x1, y1, x2, y2 = (int(v) for v in p.box_px)
        cv2.rectangle(image, (x1, y1), (x2, y2), GREEN, 2)
        cv2.circle(image, _pt(p.feet_px), 4, CYAN, -1)
        label = f"#{p.track_id}" if p.track_id is not None else "?"
        if p.feet_m is not None:
            label += f" ({p.feet_m[0]:.1f},{p.feet_m[1]:.1f})"
        cv2.putText(image, label, (x1, max(12, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, GREEN, 1, cv2.LINE_AA)
    if state.ball is not None:
        cv2.circle(image, _pt(state.ball.center_px), 7, CYAN, 2)
    y = 24
    cv2.putText(image, f"frame {state.frame}  {state.time_s:.2f}s", (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
    for c in calls or []:
        y += 24
        cv2.putText(image, f"{c.rule}: {c.verdict}", (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, RED, 2, cv2.LINE_AA)
    return image


def draw_grid(image: np.ndarray, step: int = 100) -> np.ndarray:
    """Pixel grid with labels, to read corner positions off a saved frame."""
    import cv2

    h, w = image.shape[:2]
    for x in range(0, w, step):
        cv2.line(image, (x, 0), (x, h), GREY, 1)
        cv2.putText(image, str(x), (x + 2, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.4, GREY, 1)
    for y in range(0, h, step):
        cv2.line(image, (0, y), (w, y), GREY, 1)
        cv2.putText(image, str(y), (2, y - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.4, GREY, 1)
    return image
