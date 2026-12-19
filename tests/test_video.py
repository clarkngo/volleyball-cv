"""Video input, the court tool and the on-court filter.

Video tests write a short synthetic clip, so they need OpenCV (the "video" extra) and
are skipped without it. No model is downloaded: the "replay" model returns labels.
"""

import csv
import json
from pathlib import Path

import numpy as np
import pytest

from vbcv.build import build_state, on_court
from vbcv.court import Court
from vbcv.court_tool import parse_corners, save_court
from vbcv.detections import Dets, read_labels_csv
from vbcv.runner import select

ROOT = Path(__file__).resolve().parents[1]
LABELS = ROOT / "examples" / "labels_example.csv"
COURT = ROOT / "examples" / "court_example.json"


def test_on_court():
    assert on_court((9, 4.5)) and on_court((18.5, -0.5), margin_m=1.0)
    assert not on_court((18.5, 4), margin_m=0.0) and not on_court((5, -2), margin_m=1.0)


def test_court_margin_drops_people_off_court():
    court = Court.from_json(COURT)
    feet = {"player": (9, 4.5), "referee": (9, -2.5), "fan": (20, 4)}
    rows = []
    for x_m, y_m in feet.values():
        fx, fy = court.to_image((x_m, y_m))
        rows.append({"class_name": "person", "xyxy": (fx - 10, fy - 60, fx + 10, fy)})
    dets = Dets.from_rows(rows)
    assert len(build_state(0, 0, dets, court).players) == 3
    kept = build_state(0, 0, dets, court, court_margin_m=1.0).players
    assert [tuple(round(v) for v in p.feet_m) for p in kept] == [(9, 4)] or len(kept) == 1


def test_select_by_class():
    dets, _, _ = read_labels_csv(LABELS)
    d = dets[3]  # two players and a ball
    assert len(select(d, {"ball"})) == 1 and len(select(d, {"player"})) == 2


def test_parse_and_save_corners(tmp_path):
    corners = parse_corners("120,690 1160,690 850,170 430,170")
    assert corners["far_left"] == (430, 170)
    out = tmp_path / "court.json"
    save_court(corners, out, {"video": "x.mp4", "at_s": 3})
    again = Court.from_json(out)
    assert again.to_court((850, 170)) == pytest.approx((18, 9), abs=1e-6)
    assert json.loads(out.read_text())["source"]["at_s"] == 3
    with pytest.raises(ValueError):
        parse_corners("1,2 3,4 5,6")


def test_named_points_when_far_end_is_hidden():
    """A camera behind one end may only see the near half: corners + centre line work."""
    ref = Court.from_json(COURT)
    names = ["near_left", "near_right", "center_right", "center_left"]
    from vbcv.court import LANDMARKS_M

    text = " ".join(f"{n}={ref.to_image(LANDMARKS_M[n])[0]},{ref.to_image(LANDMARKS_M[n])[1]}" for n in names)
    half = Court(parse_corners(text))
    for pt in [(3, 2), (8.9, 7), (15, 4)]:
        assert half.to_court(ref.to_image(pt)) == pytest.approx(pt, abs=1e-6)
    with pytest.raises(ValueError, match="one line"):
        Court({"near_left": (0, 0), "center_left": (1, 1), "far_left": (2, 2), "near_right": (5, 0)})


@pytest.fixture
def clip(tmp_path):
    cv2 = pytest.importorskip("cv2")
    path = tmp_path / "clip.mp4"
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30, (1280, 720))
    for i in range(13):
        img = np.full((720, 1280, 3), 40, np.uint8)
        cv2.putText(img, str(i), (50, 100), cv2.FONT_HERSHEY_SIMPLEX, 2, (255, 255, 255), 3)
        out.write(img)
    out.release()
    return path


def test_video_runs_rules_end_to_end(clip, tmp_path):
    """A 13-frame video + the replay 'model' gives the same calls as the labels file."""
    from vbcv.runner import main

    calls, tracks, drawn = tmp_path / "calls.csv", tmp_path / "tracks.csv", tmp_path / "drawn.mp4"
    rc = main(["--video", str(clip), "--court", str(COURT), "--model", f"replay:{LABELS}",
               "--tracker", "none", "--rules", "center_line",
               "--out", str(calls), "--tracks-out", str(tracks), "--draw", str(drawn)])
    assert rc == 0
    rows = list(csv.DictReader(open(calls)))
    assert [(r["rule"], r["frame"], r["verdict"]) for r in rows] == [("center_line", "9", "fault")]
    assert drawn.stat().st_size > 0
    # the tracks file is itself a labels file
    dets, _, _ = read_labels_csv(tracks)
    assert len(dets) == 13


def test_start_and_seconds(clip):
    from vbcv.runner import iter_video

    frames = [f for f, _, _ in iter_video(clip, start_s=0.2, seconds=0.1)]
    assert frames == [6, 7, 8]


def test_bytetrack_gives_ids(clip):
    pytest.importorskip("supervision")
    from vbcv.models import load_detector
    from vbcv.runner import frames_from_video, make_tracker

    det = load_detector(f"replay:{LABELS}")
    states = [s for _, s in frames_from_video(clip, det, Court.from_json(COURT), make_tracker("bytetrack", 30),
                                              court_margin_m=None)]
    ids = {p.track_id for s in states[2:] for p in s.players}
    assert None not in ids and len(ids) == 2


def test_court_tool_frame_and_check(clip, tmp_path):
    from vbcv.court_tool import main

    assert main(["frame", str(clip), "--at", "0.1", "--out", str(tmp_path / "f.png")]) == 0
    assert main(["save", "--corners", "120,690 1160,690 850,170 430,170", "--out", str(tmp_path / "c.json"),
                 "--video", str(clip), "--check", str(tmp_path / "chk.png")]) == 0
    assert (tmp_path / "f.png").exists() and (tmp_path / "chk.png").exists()
