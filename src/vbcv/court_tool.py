"""Make a court file for a camera: find the 4 court corners on one frame.

Three ways, all ending in the same court JSON:

    # 1. Click the corners in a window (needs the GUI build: pip install opencv-python)
    vbcv-court click match.mp4 --at 12 --out court.json

    # 2. Save a frame with a pixel grid, read the corners off it, then type them in
    vbcv-court frame match.mp4 --at 12 --out frame.png
    vbcv-court save --corners "120,690 1160,690 850,170 430,170" --out court.json \\
        --video match.mp4 --at 12 --check check.png

    #    Far end line hidden (camera behind one end)? Name any 4 points instead:
    vbcv-court save --corners "near_left=47,1045 near_right=2020,1026 center_right=1465,742 center_left=356,742" ...

    # 3. Check an existing court file: draws the court lines over a frame
    vbcv-court check court.json match.mp4 --at 12 --out check.png

Corner order: near_left, near_right, far_right, far_left. "Near" is the end line closest
to the camera; "left" is on your left when you look from the camera. If the camera is at
the side of the court instead, pick either end line as "near": the court is symmetric,
but keep the same choice for every clip from that camera.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from vbcv.court import CORNER_NAMES, LANDMARKS_M, Court


def read_frame(video: str | Path, at_s: float = 0.0) -> np.ndarray:
    import cv2

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise SystemExit(f"cannot open video: {video}")
    cap.set(cv2.CAP_PROP_POS_MSEC, at_s * 1000)
    ok, image = cap.read()
    cap.release()
    if not ok:
        raise SystemExit(f"cannot read a frame at {at_s}s from {video}")
    return image


def parse_corners(text: str) -> dict[str, tuple[float, float]]:
    """``"x,y x,y x,y x,y"`` (near_left, near_right, far_right, far_left), or named points
    ``"near_left=x,y center_left=x,y ..."`` for any 4+ landmarks."""
    tokens = text.replace(";", " ").split()
    if all("=" in t for t in tokens):
        out = {}
        for t in tokens:
            name, xy = t.split("=", 1)
            if name not in LANDMARKS_M:
                raise ValueError(f"unknown court point {name!r}; use: {', '.join(LANDMARKS_M)}")
            out[name] = tuple(float(v) for v in xy.split(","))
        if len(out) < 4:
            raise ValueError("give at least 4 named court points")
        return out
    pts = [tuple(float(v) for v in p.split(",")) for p in tokens]
    if len(pts) != 4 or any(len(p) != 2 for p in pts):
        raise ValueError('give 4 corners as "x,y x,y x,y x,y" (near_left, near_right, far_right, far_left), '
                         'or named points like "near_left=x,y center_left=x,y ..."')
    return dict(zip(CORNER_NAMES, pts))


def save_court(corners: dict[str, tuple[float, float]], out: str | Path, source: dict | None = None) -> Court:
    court = Court(corners)  # validates
    data = {"image_corners_px": {k: [round(v[0], 1), round(v[1], 1)] for k, v in corners.items()}}
    if source:
        data["source"] = source
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(data, indent=2) + "\n")
    return court


def write_check(court: Court, image: np.ndarray, out: str | Path) -> None:
    import cv2

    from vbcv.draw import draw_court

    Path(out).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), draw_court(image.copy(), court))


def click_corners(image: np.ndarray) -> dict[str, tuple[float, float]]:
    """Open a window and collect 4 clicks. Backspace undoes, Esc quits."""
    import cv2

    pts: list[tuple[float, float]] = []
    win = "Click: " + ", ".join(CORNER_NAMES) + "  (Backspace = undo, Esc = quit)"

    def on_mouse(event, x, y, *_):
        if event == cv2.EVENT_LBUTTONDOWN and len(pts) < 4:
            pts.append((float(x), float(y)))

    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(win, on_mouse)
    while len(pts) < 4:
        view = image.copy()
        for name, p in zip(CORNER_NAMES, pts):
            cv2.circle(view, (int(p[0]), int(p[1])), 6, (60, 60, 255), -1)
            cv2.putText(view, name, (int(p[0]) + 8, int(p[1]) - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (60, 60, 255), 2)
        cv2.putText(view, f"next: {CORNER_NAMES[len(pts)]}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 220, 255), 2)
        cv2.imshow(win, view)
        key = cv2.waitKey(30) & 0xFF
        if key == 27:
            cv2.destroyAllWindows()
            raise SystemExit("cancelled")
        if key in (8, 127) and pts:
            pts.pop()
    cv2.destroyAllWindows()
    return dict(zip(CORNER_NAMES, pts))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Make or check a court file (4 court corners in pixels).")
    sub = ap.add_subparsers(dest="cmd", required=True)

    f = sub.add_parser("frame", help="save one frame with a pixel grid, to read corners from")
    f.add_argument("video"); f.add_argument("--at", type=float, default=0.0, help="seconds")
    f.add_argument("--out", required=True); f.add_argument("--grid", type=int, default=100)

    s = sub.add_parser("save", help="write a court file from typed-in corners")
    s.add_argument("--corners", required=True,
                   help='"x,y x,y x,y x,y" (near_left near_right far_right far_left) or "name=x,y ..." for any 4+ of: '
                        + ", ".join(LANDMARKS_M))
    s.add_argument("--out", required=True)
    s.add_argument("--video"); s.add_argument("--at", type=float, default=0.0)
    s.add_argument("--check", help="with --video: write a picture with the court drawn on")

    c = sub.add_parser("click", help="click the corners in a window")
    c.add_argument("video"); c.add_argument("--at", type=float, default=0.0)
    c.add_argument("--out", required=True); c.add_argument("--check")

    k = sub.add_parser("check", help="draw an existing court file over a frame")
    k.add_argument("court"); k.add_argument("video"); k.add_argument("--at", type=float, default=0.0)
    k.add_argument("--out", required=True)

    a = ap.parse_args(argv)
    if a.cmd == "frame":
        import cv2

        from vbcv.draw import draw_grid

        image = read_frame(a.video, a.at)
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(a.out, draw_grid(image, a.grid))
        print(f"{image.shape[1]}x{image.shape[0]} frame -> {a.out}")
    elif a.cmd in ("save", "click"):
        source = {"video": Path(a.video).name, "at_s": a.at} if a.video else None
        image = read_frame(a.video, a.at) if a.video else None
        corners = parse_corners(a.corners) if a.cmd == "save" else click_corners(image)
        court = save_court(corners, a.out, source)
        print(f"court -> {a.out}")
        if a.check and image is not None:
            write_check(court, image, a.check)
            print(f"check picture -> {a.check}")
    elif a.cmd == "check":
        write_check(Court.from_json(a.court), read_frame(a.video, a.at), a.out)
        print(f"check picture -> {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
