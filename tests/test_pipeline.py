"""End to end on the synthetic example: labels CSV -> court -> frame states -> rules -> calls."""

from pathlib import Path

import pytest

from vbcv.build import build_state
from vbcv.court import Court
from vbcv.detections import Dets, ball_point, read_labels_csv
from vbcv.rules import BallInOut, CenterLineFault
from vbcv.runner import main, run, states_from_labels

ROOT = Path(__file__).resolve().parents[1]
LABELS = ROOT / "examples" / "labels_example.csv"
COURT = ROOT / "examples" / "court_example.json"


def test_example_clip_gives_expected_calls():
    court = Court.from_json(COURT)
    calls = run(states_from_labels(LABELS, court), [CenterLineFault(), BallInOut()])
    assert [(c.rule, c.frame, c.verdict) for c in calls] == [("center_line", 9, "fault"), ("ball_in_out", 12, "in")]
    assert calls[1].evidence["margin_m"] == pytest.approx(0.05, abs=0.01)


def test_labels_keep_events_and_times():
    dets, times, events = read_labels_csv(LABELS)
    assert events[0] == {"event": "serve"}
    assert times[3] == pytest.approx(0.1)
    assert len(dets[0]) == 2  # two players, no ball


def test_airborne_ball_is_not_mapped_to_the_floor():
    court = Court.from_json(COURT)
    state = build_state(0, 0.0, ball_point(640, 300), court)
    assert state.ball is not None and state.ball.court_m is None


def test_any_supervision_like_object_works():
    """Model output with class ids only, plus a names map (as from a COCO model)."""
    import numpy as np

    dets = Dets(xyxy=np.array([[100, 100, 140, 220], [300, 50, 308, 58]], float), confidence=np.array([0.9, 0.6]),
                class_id=np.array([0, 32]), tracker_id=np.array([4, -1]), data={})
    state = build_state(5, 0.2, dets, None, names={0: "person", 32: "sports ball"})
    assert state.players[0].track_id == 4 and state.players[0].feet_px == (120, 220)
    assert state.ball.center_px == (304, 54)


def test_cli_writes_calls(tmp_path):
    out = tmp_path / "calls.csv"
    assert main(["--labels", str(LABELS), "--court", str(COURT), "--out", str(out)]) == 0
    assert out.read_text().splitlines()[0].startswith("rule,frame,time_s,verdict,confidence")
