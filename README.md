# volleyball-cv

[![tests](https://github.com/clarkngo/volleyball-cv/actions/workflows/tests.yml/badge.svg)](https://github.com/clarkngo/volleyball-cv/actions/workflows/tests.yml)

Shared code for a volleyball computer vision research project: detect the court, players and ball with any model, then check volleyball rules. Research notes, meetings and reading live in [volleyball-cv-lab](https://clarkngo.github.io/volleyball-cv-lab/).

One small Python package so **any model** can feed **any rule**. Each team member owns one rule; the rules combine because they all read the same per-frame format.

```text
any model ──► Detections ──► Court mapping ──► FrameState ──► Rules ──► Calls
(adapter)     (one format)   (pixels → m)                     (one per member)
```

| Layer | File | What it does |
|---|---|---|
| Detections | [`src/vbcv/detections.py`](src/vbcv/detections.py) | One format for every source: supervision's `sv.Detections`, or a numpy stand-in with the same attributes. Adapters for hand labels (CSV), a TrackNet ball point, Ultralytics YOLO, and any model whose `predict` returns `sv.Detections` (e.g. RF-DETR). |
| Court | [`src/vbcv/court.py`](src/vbcv/court.py) | Homography from 4 clicked corners; `to_court(pixel) → metres`; `is_in`; court constants (18 × 9 m, centre line at X = 9). |
| Frame state | [`src/vbcv/state.py`](src/vbcv/state.py), [`build.py`](src/vbcv/build.py) | Per frame: players (track id, box, feet in pixels and metres) and the ball (pixels; metres only on the landing frame). |
| Rules | [`src/vbcv/rules/`](src/vbcv/rules/) | One file per rule, all with the same `update(state) → calls` interface. |
| Models | [`src/vbcv/models.py`](src/vbcv/models.py) | Loads any detector by name, `family:variant`, so models are a setting, not code. |
| Compare | [`src/vbcv/evaluate.py`](src/vbcv/evaluate.py) | Runs several models on the same frames; reports speed, and player and ball precision/recall against labels. |
| Runner | [`src/vbcv/runner.py`](src/vbcv/runner.py) | Plays a clip through the rules and writes one timeline of calls. |

The core needs only **numpy**. Supervision (MIT) and model libraries are optional installs. Ultralytics is AGPL-3.0, so it stays optional and the core stays permissive.

## Try it

```bash
python3 -m pytest -q
```

```bash
PYTHONPATH=src python3 -m vbcv --labels examples/labels_example.csv --court examples/court_example.json
```

The example is **synthetic**: player 1 steps past the centre line (a fault at frame 9) and the ball lands 5 cm inside the far end line (in, at frame 12).

To install the package with extras in a virtual environment:

```bash
python3 -m venv .venv && source .venv/bin/activate && pip install -e ".[dev,supervision]"
```

## Swap and compare models

Every model is named `family:variant`. That covers both kinds of comparison: **different brands** and **sizes within one family**.

| Family | Variants | Licence | Install |
|---|---|---|---|
| `ultralytics` | `yolo26n.pt` … `yolo26x.pt`, `yolo11s.pt`, `yolov8m.pt`, or your own trained `.pt` | AGPL-3.0 | `pip install ultralytics supervision` |
| `rfdetr` | `nano`, `small`, `medium`, `base`, `large` | Apache 2.0 (nano–large) | `pip install rfdetr` |
| `transformers` | any Hugging Face object-detection id, e.g. `PekingU/rtdetr_r50vd` | depends on the model card | `pip install transformers torch supervision` |
| `replay` | a labels CSV | — | none: replays labels as a perfect "model", for testing |

```bash
python3 -m vbcv.evaluate --video clip.mp4 --labels clip_labels.csv --models ultralytics:yolo26n.pt,ultralytics:yolo26s.pt,rfdetr:nano --out outputs/compare.csv
```

It prints one row per model: licence, milliseconds per frame, frames per second, and player and ball precision and recall. Players match a label at IoU ≥ 0.5; the ball matches if its centre is within 10 pixels, because IoU is too harsh for a ball a few pixels wide.

To add a family, write a `load(variant) -> detector` function in `models.py` and decorate it with `@register("name", licence="…")`. A TrackNet family belongs here once someone wraps it.

The real-model loaders are written but **not yet run** in this repo; the stand-in `replay` family is what the tests use.

## Write a rule

1. Copy [`rules/_template.py`](src/vbcv/rules/_template.py) to `rules/<your_rule>.py`.
2. Read only from `FrameState`. If you need something it doesn't have (say, pose keypoints), add a field there so every rule gets it.
3. Return a `Call` with `verdict`, `confidence` and `evidence` (the positions and frames you used), so anyone can check the call.
4. Add `tests/test_<your_rule>.py` with made-up frames: one clear fault, one clear non-fault, one borderline case. See [`tests/test_center_line.py`](tests/test_center_line.py).
5. Register it in `RULES` in [`rules/__init__.py`](src/vbcv/rules/__init__.py).

You don't need a working model to start: write labels by hand in the CSV format below, and swap in a model later without changing the rule.

## Rules and owners

Ordered from easiest to hardest. Rules 1 and 2 don't need the ball, so they can show results first.

| # | Rule (FIVB) | Needs | Status | Owner |
|---|---|---|---|---|
| 1 | Centre-line foot fault (11.2.2.1) | Players + court | **Example done**: [`center_line.py`](src/vbcv/rules/center_line.py) | |
| 2 | Server foot fault (12.4.3) | Players + court + serve moment | Not started | |
| 3 | Ball in / out on landing (8.3, 8.4) | Ball + landing frame + court | **Stub**: trusts a labeled landing frame ([`ball_in_out.py`](src/vbcv/rules/ball_in_out.py)) | |
| 4 | Rally end / dead ball | Ball on floor, or VNL-STES "score" events | Not started | |
| 5 | Team touches (max 3, rule 9.1) | Ball–player contact + net crossing | Not started | |
| later | Positional fault, back-row attack, antenna | Player names, height | Needs jersey recognition or more cameras | |
| core | Formats, adapters, court calibration, golden clips | — | Scaffold done | |

## File formats

**Labels CSV** (hand labels, or exported model output). Only `frame`, `class` and a position are required.

| Column | Meaning |
|---|---|
| `frame`, `time_s` | Frame number; time in seconds (else `frame / fps`) |
| `class` | `player` / `person`, `ball` / `sports ball`; empty for a frame-level event |
| `x1, y1, x2, y2` | Box in pixels. For a ball, `x1, y1` alone is its centre |
| `track_id` | Same number for the same player across frames |
| `score` | Confidence, default 1 |
| `on_floor` | `true` on the frame the ball lands |
| `event` | Frame-level label, e.g. `serve` |

**Court JSON**: the four court corners clicked on one frame from a fixed camera, in pixels: `near_left`, `near_right`, `far_right`, `far_left`. "Near" is the end line closest to the camera. See [`examples/court_example.json`](examples/court_example.json).

## Known limits

- **Jumping players:** feet come from the bottom of the box, which is in the air during a jump, so the floor mapping is wrong. Pose keypoints (ankles) would fix it.
- **Ball in the air:** the court mapping is only valid on the floor, so the ball gets court metres only on its landing frame.
- **Landing frame:** comes from labels for now; detecting it from the ball's path is part of rule 3.
- **Confidence values** are placeholders (farther from the line means surer) until we measure accuracy on real clips.
- **Live model adapters** (`ultralytics_detector`, `states_from_video`) are written but untested here: they need `opencv-python`, `supervision` and model weights.
