"""WASB ball tracker as a ball model: ``--ball-model wasb:wasb_volleyball_best.pth.tar``.

WASB (Tarashima et al., BMVC 2023, https://github.com/nttcom/WASB-SBDT, MIT licence) is a
small HRNet that takes 3 frames at once and outputs a heat map of where the ball is. Its
published volleyball model learned from TV footage filmed high at the side of the court:
on our clips it finds the ball as often as the best YOLO from a high camera at about 8x the
speed, but misses most of it from low or corner cameras (see the progress page).

Setup (neither file is in this repo):

    git clone https://github.com/nttcom/WASB-SBDT          # we import its HRNet
    export VBCV_WASB_SRC=$PWD/WASB-SBDT/src                # or pass code=... to load_detector
    # weights: wasb_volleyball_best.pth.tar (6 MB), linked in WASB-SBDT's MODEL_ZOO.md
    pip install torch omegaconf

The runner calls a detector once per frame, in order. This one keeps the last 3 frames and
reports the ball in the newest: one network pass per frame (WASB's own evaluation does one
pass per 3 frames, so it is about 3x faster in batch). Each heat-map blob above
``threshold`` becomes a ball candidate; its score is the blob's peak heat (0-1).

WASB gives the ball's centre, not its box, while the landing finder uses the bottom of the
ball. The box is drawn ``radius_px`` around the centre: 8 px for 1080p by default (scaled
with the frame height), about right for a ball in mid-court from an end-line camera. Set
it for your camera: at the far end of our corner clip 1 px is 14 cm of floor.
"""

from __future__ import annotations

import os
from collections import deque
from typing import Any, Callable

import numpy as np

from vbcv.detections import Dets

INPUT_W, INPUT_H = 512, 288
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def input_transform(width: int, height: int) -> np.ndarray:
    """2x3 affine map from image pixels to WASB's 512x288 input (scale to fit, centred)."""
    s = INPUT_W / max(width, height)
    return np.array([[s, 0, INPUT_W / 2 - s * width / 2], [0, s, INPUT_H / 2 - s * height / 2]], np.float32)


def preprocess(image_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """BGR frame -> (3x288x512 normalised float array, affine used)."""
    import cv2

    h, w = image_bgr.shape[:2]
    m = input_transform(w, h)
    x = cv2.warpAffine(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB), m, (INPUT_W, INPUT_H), flags=cv2.INTER_LINEAR)
    return ((x.astype(np.float32) / 255 - MEAN) / STD).transpose(2, 0, 1), m


def heat_blobs(heat: np.ndarray, threshold: float = 0.5) -> list[tuple[float, float, float]]:
    """Connected areas above ``threshold`` -> (x, y, peak) with x, y the heat-weighted centre."""
    import cv2

    if heat.max() <= threshold:
        return []
    n, labels = cv2.connectedComponents((heat > threshold).astype(np.uint8))
    out = []
    for k in range(1, n):
        ys, xs = np.nonzero(labels == k)
        w = heat[ys, xs]
        out.append((float((xs * w).sum() / w.sum()), float((ys * w).sum() / w.sum()), float(w.max())))
    return out


class WasbBall:
    """Detector: image -> ball candidates. ``heatmaps`` maps a (9, 288, 512) array (3 frames,
    oldest first) to (3, 288, 512) heat in 0-1; :func:`load_wasb` supplies the real network."""

    def __init__(self, heatmaps: Callable[[np.ndarray], np.ndarray], threshold: float = 0.5,
                 radius_px: float | None = None):
        self.heatmaps, self.threshold, self.radius_px = heatmaps, threshold, radius_px
        self._frames: deque[np.ndarray] = deque(maxlen=3)

    def reset(self) -> None:
        self._frames.clear()

    def __call__(self, image: np.ndarray) -> Dets:
        import cv2

        x, m = preprocess(image)
        if not self._frames:                      # first frame: pad the window with it
            self._frames.extend([x, x])
        self._frames.append(x)
        heat = self.heatmaps(np.concatenate(list(self._frames), 0))[-1]
        inv = cv2.invertAffineTransform(m)
        r = self.radius_px if self.radius_px is not None else 8.0 * image.shape[0] / 1080
        rows = []
        for bx, by, peak in heat_blobs(heat, self.threshold):
            cx, cy = inv @ np.array([bx, by, 1.0])
            rows.append({"class_name": "ball", "score": peak, "xyxy": (cx - r, cy - r, cx + r, cy + r)})
        return Dets.from_rows(rows)


def load_wasb(weights: str, code: str | None = None, device: str | None = None, threshold: float = 0.5,
              radius_px: float | None = None) -> WasbBall:
    """The real network. ``code``: WASB-SBDT's ``src`` folder (default: $VBCV_WASB_SRC)."""
    import importlib.util

    import torch
    from omegaconf import OmegaConf

    code = code or os.environ.get("VBCV_WASB_SRC")
    hrnet_py = os.path.join(code or "", "models", "hrnet.py")
    if not code or not os.path.isfile(hrnet_py):
        raise FileNotFoundError("WASB needs its code: git clone https://github.com/nttcom/WASB-SBDT and set "
                                "VBCV_WASB_SRC=<that folder>/src")
    # Load only its network file (it needs just torch). Putting WASB's src on sys.path would
    # hide other packages: it has its own "models" and "trackers" folders.
    spec = importlib.util.spec_from_file_location("vbcv_wasb_hrnet", hrnet_py)
    hrnet = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(hrnet)  # type: ignore[union-attr]
    HRNet = hrnet.HRNet

    if device is None:
        device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    net = HRNet(OmegaConf.load(os.path.join(code, "configs", "model", "wasb.yaml")))
    ckpt = torch.load(weights, map_location="cpu", weights_only=True)
    net.load_state_dict(ckpt["model_state_dict"])
    net = net.to(device).eval()

    @torch.no_grad()
    def heatmaps(x: np.ndarray) -> np.ndarray:
        out = net(torch.from_numpy(x[None]).to(device))[0]
        return torch.sigmoid(out)[0].cpu().numpy()

    return WasbBall(heatmaps, threshold=threshold, radius_px=radius_px)


def _loader(variant: str, code: str | None = None, threshold: float = 0.5, radius_px: float | None = None,
            device: str | None = None, **_: Any) -> WasbBall:
    # ``conf`` and ``imgsz`` (the YOLO ball settings) are ignored: WASB has its own threshold and size.
    return load_wasb(variant, code=code, device=device, threshold=threshold, radius_px=radius_px)
