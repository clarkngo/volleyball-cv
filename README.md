# volleyball-cv

[![tests](https://github.com/clarkngo/volleyball-cv/actions/workflows/tests.yml/badge.svg)](https://github.com/clarkngo/volleyball-cv/actions/workflows/tests.yml)

Shared code for a volleyball computer vision research project: detect the court, players and ball with any model, then check volleyball rules. Research notes, meetings and reading live in [volleyball-cv-lab](https://clarkngo.github.io/volleyball-cv-lab/).

**Progress and findings:** https://clarkngo.github.io/volleyball-cv/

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
| Runner | [`src/vbcv/runner.py`](src/vbcv/runner.py) | Plays a labels file or a video through the rules and writes one timeline of calls; for video also a tracks file and an annotated copy. |
| Court tool | [`src/vbcv/court_tool.py`](src/vbcv/court_tool.py) | Makes a court file for a camera from 4 court points, and draws it over a frame to check it. |

The core needs only **numpy**. Supervision (MIT) and model libraries are optional installs. Ultralytics is AGPL-3.0, so it stays optional and the core stays permissive.


## Rally comics

[Rally comics](https://clarkngo.github.io/animation-styles/rally-comics/) turns ball flights from a `tracks.csv` into inked comic panels. Load your own file there.

## Try it

```bash
python3 -m pytest -q
```

```bash
PYTHONPATH=src python3 -m vbcv --labels examples/labels_example.csv --court examples/court_example.json
```

The example is **synthetic**: player 1 steps past the centre line (a fault at frame 9) and the ball lands 5 cm inside the far end line (in, at frame 12).

### On a real clip

The repo includes an 8-second sample clip of recreational play (see [`videos/`](videos/README.md)). In a virtual environment:

```bash
python3 -m venv .venv && source .venv/bin/activate && pip install -e ".[dev,video,ultralytics]"
```

```bash
vbcv-run --video videos/rec-gym-corner-cam-2026-10-21-8s.mp4 --draw outputs/annotated.mp4 --tracks-out outputs/tracks.csv
```

Then open `outputs/annotated.mp4`. The first run downloads the YOLO11 nano model (about 5 MB). Try `--model ultralytics:yolo11s.pt` to see a bigger model. On this clip it found the ball in 31% of frames instead of 13%, at half the speed:

| Model | Speed (laptop CPU) | Ball found | People per frame |
|---|---|---|---|
| `yolo11n.pt` | 26 frames/s | 13% of frames | 9 |
| `yolo11s.pt` | 13 frames/s | 31% | 10 |
| `yolo11m.pt` | 7 frames/s | 31% | 10 |

## Run on a video

```bash
pip install -e ".[video,ultralytics]"
```

**1. Make a court file for the camera** (once per camera position). Save a frame with a pixel grid, read off 4 court points, then check the drawn court lines match the painted ones:

```bash
vbcv-court frame match.mp4 --at 2 --out frame.png
```

```bash
vbcv-court save --corners "near_left=47,1045 near_right=2020,1026 center_right=1465,742 center_left=356,742" --out court.json --video match.mp4 --at 2 --check check.png
```

Use the 4 corners if you can see them; otherwise any 4 of: `near_left`, `near_right`, `far_left`, `far_right`, `center_left`, `center_right`, `near_attack_left`, `near_attack_right`, `far_attack_left`, `far_attack_right` (no 3 on one line). A point may be just off-screen: extend the painted lines to find it. With the full OpenCV build, `vbcv-court click match.mp4 --out court.json` lets you click the 4 corners instead.

**2. Run the rules:**

```bash
vbcv-run --video match.mp4 --court court.json --start 30 --seconds 10 --out outputs/calls.csv --tracks-out outputs/tracks.csv --draw outputs/annotated.mp4
```

- Detection uses `--model` (default `ultralytics:yolo11n.pt`, downloaded on first use; any `family:variant` works).
- Players are tracked with ByteTrack (Roboflow's `trackers` package, Apache 2.0); `--tracker none` turns it off.
- People more than `--court-margin` metres (default 1) outside the court lines are dropped: benches, referees, fans.
- `--draw` writes a copy of the video with the court lines, player boxes, ids, court positions and calls, to check results by eye.
- `--tracks-out` writes what the pipeline kept in the labels CSV format. Fix it by hand and run it back with `--labels`: model output becomes a head start on ground truth.

### First real test: TU Graz VB14

We ran the pipeline on 8 s (205 frames) of `graz-arbesbach_2.avi` from the [Volleyball Activity Dataset 2014](https://www.tugraz.at/institute/icg/research/team-bischof/learning-recognition-surveillance/downloads/vb14) (TU Graz; 1080p, 25 fps, camera behind one end line). Its court file is [`examples/graz_vb14_court.json`](examples/graz_vb14_court.json). The video is not in this repo.

- **Court:** the far end line is hidden behind the net, so the court file uses the near corners and the centre-line ends. The far corners it predicts land where the painted sidelines visibly end: a good independent check.
- **Detection and tracking:** YOLO11n found every player; the court margin dropped the benches, fans and the referee on his stand. 21 frames/s on a laptop CPU, no GPU.
- **Centre-line rule: not usable from this camera.** At the net, 1 pixel covers 5.5 cm of floor along the court (1.9 cm at the near end line). The rule's threshold is under 3 px, while box bottoms wobble by 5–10 px, so it made 8 false calls in 8 s of normal play, all 0.2–0.6 m past the line. A further 3 calls (1.4–4.7 m past) were ids swapped between players on opposite sides of the net; those are now ignored. This rule needs a side camera level with the net.

### Where the ball lands

Video runs find ball landings for you: after detecting every frame, the runner looks for bounces in the ball's path over the whole clip and marks them, so `ball_in_out` can judge them. The ball is small, so give it its own bigger model at full resolution:

```bash
vbcv-run --video videos/rec-gym-corner-cam-2026-10-21-8s.mp4 --seconds 4.6 \
         --court examples/rec_gym_corner_court.json --rules ball_in_out \
         --model ultralytics:yolo11s.pt --ball-model ultralytics:yolo11m.pt --ball-imgsz 1920
```

That gives one call: frame 75, **in**, 3.5 m inside the far end line (about 3 minutes on a laptop CPU; the ball model is the slow part). `--no-landings` turns the step off.

**From a high camera, use the WASB ball tracker instead** ([`src/vbcv/wasb.py`](src/vbcv/wasb.py)). It looks at 3 frames at once and runs the whole pipeline about 5× faster than a 1280 px YOLO ball model. It needs WASB-SBDT's code (MIT) and its 6 MB volleyball weights, which aren't in this repo:

```bash
git clone https://github.com/nttcom/WASB-SBDT && export VBCV_WASB_SRC=$PWD/WASB-SBDT/src
pip install torch omegaconf      # weights: wasb_volleyball_best.pth.tar, linked in WASB-SBDT's MODEL_ZOO.md
vbcv-run --video match.mp4 --court court.json --ball-model wasb:wasb_volleyball_best.pth.tar
```

On our high end-line clip it kept the ball on its path in 74% of frames (YOLO11-m at 1280: 32%) and found 3 of the 5 reference turn points (YOLO: 2). Checked by eye, only 2 of its 7 turn points there are floor bounces: the rest are players touching the ball, which the landing finder now skips (below), at 7.5 frames/s for the whole pipeline against 1.5. From low or corner cameras it misses most of the ball: keep YOLO there. WASB gives the ball's centre, so the touch point assumes a ball radius (`radius_px`, 8 px at 1080p by default).

**Player touches are not landings.** A set, a pass or a block also turns the ball from falling to rising. When the turn point is inside a player's box and above their feet (the bottom 20% of the box), `mark_landings` treats it as a touch: it isn't judged, and it's recorded on that frame as `extra["player_touch_px"]`. A ball landing next to someone's feet still counts. On our high end-line and sand clips this skipped all 8 touches and kept all 3 floor bounces. `skip_touches=False` turns it off.

On its own, [`src/vbcv/landing.py`](src/vbcv/landing.py) finds bounces from any per-frame ball detections. It joins them into a path, ignores balls that sit still, and takes the touch point where a line through the falling points meets a line through the rising ones (the tennis "Cyclops" idea).

```python
from vbcv.landing import BallPoint, bounces

points = [BallPoint(frame, x_center, box_bottom, score) for ...]   # e.g. from tracks.csv
for b in bounces(points):
    print(b.frame, b.touch_px)          # map with court.to_court(b.touch_px)
```

On the sample clip it finds the rally 1 landing at frame 75 (2.50 s). With the clip's court file, [`examples/rec_gym_corner_court.json`](examples/rec_gym_corner_court.json) (first shot only, 0–4.7 s), that touch maps to about 2–4 m inside the far end line: in. The court file's `source` note explains how it was built from the antennas and the net post when the floor's own lines can't be trusted. Results and pictures are on the [progress page](https://clarkngo.github.io/volleyball-cv/#rec-gym).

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

### Which YOLO model for which rule

`bench/run_models.py` runs YOLO11 (n–x), YOLO26 (n–m) and YOLO11 pose (n–m) at 640 and 1280 px on four clips from four camera spots; `bench/score_models.py` scores them. Short version:

| Need | Use | Faster |
|---|---|---|
| Ball (in/out, touches) | RF-DETR-M as `--ball-model rfdetr:medium`; YOLO11-m at 1280 from a corner camera | WASB from a high camera |
| Players, including the far team | YOLO26-m at 1280 | YOLO26-s at 1280 |
| Feet and arms (foot faults, actions) | YOLO11-s pose at 1280, near players only | YOLO11-n pose at 1280 |

Picture size matters more than model size: at 640 px every model misses most of the ball and many far players. Full tables and caveats are on the [progress page](https://clarkngo.github.io/volleyball-cv/#models).

Against hand-labelled ball positions (4 TV sequences from the Volleyball Dataset, `bench/score_ball_labels.py`), the best YOLO model finds the ball in only 48% of frames, so the scores above, which come from agreement between models, are too high. RF-DETR-M finds 75% (`--rfdetr nano,small,medium`), and on our clips its top-scoring ball is the right one in 69% of indoor frames against 57% for the best YOLO, at about 10 frames/s.

`bench/run_wasb.py` scores the WASB ball tracker (a 3-frame heat-map network) on a Mac. From a high camera it finds the ball as often as the best YOLO at about 33 frames/s, 8× faster than YOLO11-m at 1280; from low or corner cameras it misses most of the ball.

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
| 1 | Centre-line foot fault (11.2.2.1) | Players + court + **side camera at the net** | **Example done**: [`center_line.py`](src/vbcv/rules/center_line.py); too noisy from an end-line camera | |
| 2 | Server foot fault (12.4.3) | Players + court + serve moment | Not started | |
| 3 | Ball in / out on landing (8.3, 8.4) | Ball + landing frame + court | **Landing finder works** ([`landing.py`](src/vbcv/landing.py)); the rule ([`ball_in_out.py`](src/vbcv/rules/ball_in_out.py)) still needs it wired in and a court file | |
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

**Court JSON**: 4 court points on one frame from a fixed camera, in pixels: usually the corners `near_left`, `near_right`, `far_right`, `far_left`, or any 4 named points (see "Run on a video"). "Near" is the end line closest to the camera. Make one with `vbcv-court`. Examples: [`court_example.json`](examples/court_example.json) (synthetic), [`graz_vb14_court.json`](examples/graz_vb14_court.json) (real).

## Known limits

- **Jumping players:** feet come from the bottom of the box, which is in the air during a jump, so the floor mapping is wrong. Pose keypoints (ankles) would fix it.
- **Ball in the air:** the court mapping is only valid on the floor, so the ball gets court metres only on its landing frame.
- **Landing frame:** comes from labels for now; detecting it from the ball's path is part of rule 3.
- **Confidence values** are placeholders (farther from the line means surer) until we measure accuracy on real clips.
- **Camera position decides which rules are possible.** From behind an end line, the far half of the court and the net area have coarse resolution (see the VB14 test). Net and centre-line rules need a side camera.
- **Track ids swap** when players on opposite sides of the net overlap in the image. Team from jersey colour would make sides sturdier than positions.
- **Tested models:** Ultralytics YOLO11 and YOLO26, RF-DETR Nano to Medium, and WASB (see the model map). The Hugging Face loader is written but not yet run.
