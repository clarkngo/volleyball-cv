"""Bounce finding on made-up ball paths."""

import numpy as np
import pytest

from vbcv.landing import BallPoint, bounces, drop_static, find_bounces, link_track


def falling_then_rising(touch_frame=10, touch=(500.0, 700.0), fall=12.0, rise=8.0, dx=3.0):
    pts = []
    for f in range(0, 18):
        dt = f - touch_frame
        y = touch[1] - (abs(dt) * (fall if dt < 0 else rise))
        pts.append(BallPoint(f, touch[0] + dx * dt, y))
    return pts


def test_finds_the_bounce_and_touch_point():
    out = bounces(falling_then_rising())
    assert len(out) == 1
    b = out[0]
    assert b.frame == 10
    assert b.touch_px == pytest.approx((500, 700), abs=1.5)


def test_touch_point_found_even_when_the_contact_frame_is_missing():
    """The Cyclops idea: lines before and after meet at the touch, no contact frame needed."""
    pts = [p for p in falling_then_rising() if p.frame != 10]
    b = bounces(pts)[0]
    assert b.touch_px[1] == pytest.approx(700, abs=3)


def test_still_balls_are_ignored():
    still = [BallPoint(f, 1580, 731) for f in range(20)]
    assert drop_static(still) == []
    assert bounces(still + falling_then_rising()) and len(bounces(still + falling_then_rising())) == 1


def test_a_ball_only_going_down_is_not_a_bounce():
    pts = [BallPoint(f, 300 + f, 400 + 10 * f) for f in range(12)]
    assert bounces(pts) == []


def test_small_wobble_is_not_a_bounce():
    pts = [BallPoint(f, 300 + f, 500 + (3 if f % 2 else 0)) for f in range(12)]
    assert bounces(pts) == []


def test_far_jumps_start_a_new_path():
    a = falling_then_rising()
    b = [BallPoint(f, 1500, 200 + f) for f in range(18, 30)]
    paths = link_track(a + b)
    assert len(paths) == 2 and len(find_bounces(paths[0])) == 1


def test_rally_1_landing_on_the_sample_clip_is_in():
    """The landing found on the sample clip, mapped with its court file."""
    from pathlib import Path

    from vbcv.court import Court, is_in

    court = Court.from_json(Path(__file__).parent.parent / "examples" / "rec_gym_corner_court.json")
    # the antennas stand on the sidelines, right on the centre line
    assert court.to_court((113, 823)) == pytest.approx((9, 0), abs=0.01)
    assert court.to_court((1281, 736)) == pytest.approx((9, 9), abs=0.01)
    x, y = court.to_court((527, 722))     # rally 1 touch point, frame 75
    assert is_in((x, y)) and 12 < x < 17 and 3 < y < 6


def _states_with_bounce(court, touch_m=(13.0, 4.5), n=18, touch_frame=10):
    """Frame states whose ball candidates fall to ``touch_m`` and rise again, plus a still ball."""
    from vbcv.state import FrameState

    tx, ty = court.to_image(touch_m)
    out = []
    for f in range(n):
        dt = f - touch_frame
        y = ty - abs(dt) * (12.0 if dt < 0 else 8.0)
        cands = ((tx + 3 * dt, y, 0.8), (5.0, 5.0, 0.3))   # moving ball + a spare ball sitting still
        out.append(FrameState(frame=f, time_s=f / 30, ball_candidates=cands))
    return out


def test_mark_landings_sets_the_touch_frame():
    from pathlib import Path

    from vbcv.court import Court
    from vbcv.landing import mark_landings

    court = Court.from_json(Path(__file__).parent.parent / "examples" / "court_example.json")
    states, found = mark_landings(_states_with_bounce(court), court)
    assert len(found) == 1
    marked = [s for s in states if s.ball is not None and s.ball.on_floor]
    assert [s.frame for s in marked] == [10]
    assert marked[0].ball.court_m == pytest.approx((13.0, 4.5), abs=0.05)


def test_video_run_gives_an_in_out_call(tmp_path):
    """Video + replay labels with a bouncing ball -> the runner finds the landing and judges it."""
    cv2 = pytest.importorskip("cv2")
    import csv
    from pathlib import Path

    from vbcv.court import Court
    from vbcv.runner import main

    root = Path(__file__).parent.parent
    court_path = root / "examples" / "court_example.json"
    court = Court.from_json(court_path)
    clip, labels, calls = tmp_path / "clip.mp4", tmp_path / "labels.csv", tmp_path / "calls.csv"
    out = cv2.VideoWriter(str(clip), cv2.VideoWriter_fourcc(*"mp4v"), 30, (1280, 720))
    with open(labels, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["frame", "time_s", "class", "x1", "y1", "x2", "y2", "track_id", "score", "on_floor", "event"])
        for s in _states_with_bounce(court, touch_m=(16.0, 2.0)):
            out.write(np.full((720, 1280, 3), 40, np.uint8))
            x, bottom, score = s.ball_candidates[0]
            w.writerow([s.frame, round(s.time_s, 3), "ball", x - 5, bottom - 10, x + 5, bottom, "", score, "", ""])
    out.release()
    assert main(["--video", str(clip), "--court", str(court_path), "--model", f"replay:{labels}",
                 "--tracker", "none", "--rules", "ball_in_out", "--out", str(calls)]) == 0
    rows = list(csv.DictReader(open(calls)))
    assert [(r["frame"], r["verdict"]) for r in rows] == [("10", "in")]
    assert float(rows[0]["ball_x_m"]) == pytest.approx(16.0, abs=0.1)


def _with_player(states, box, frames=range(8, 13)):
    from dataclasses import replace

    from vbcv.state import Player

    p = Player(track_id=1, box_px=box, feet_px=((box[0] + box[2]) / 2, box[3]), feet_m=None)
    return [replace(s, players=(p,)) if s.frame in frames else s for s in states]


def test_turn_at_a_players_body_is_a_touch_not_a_landing():
    from pathlib import Path

    from vbcv.court import Court
    from vbcv.landing import mark_landings

    court = Court.from_json(Path(__file__).parent.parent / "examples" / "court_example.json")
    tx, ty = court.to_image((13.0, 4.5))
    # the ball turns at chest height of a player standing there (feet 100 px lower)
    states, found = mark_landings(_with_player(_states_with_bounce(court), (tx - 30, ty - 120, tx + 30, ty + 100)), court)
    assert found == []
    assert not any(s.ball is not None and s.ball.on_floor for s in states)
    assert [s.frame for s in states if "player_touch_px" in s.extra] == [10]
    # unless told not to skip
    _, found = mark_landings(_with_player(_states_with_bounce(court), (tx - 30, ty - 120, tx + 30, ty + 100)),
                             court, skip_touches=False)
    assert len(found) == 1


def test_ball_landing_at_a_players_feet_still_counts():
    from pathlib import Path

    from vbcv.court import Court
    from vbcv.landing import mark_landings

    court = Court.from_json(Path(__file__).parent.parent / "examples" / "court_example.json")
    tx, ty = court.to_image((13.0, 4.5))
    feet = (tx - 30, ty - 200, tx + 30, ty + 5)            # ball lands by the feet: bottom of the box
    far = (tx + 200, ty - 200, tx + 260, ty)               # a player nowhere near
    assert len(mark_landings(_with_player(_states_with_bounce(court), feet), court)[1]) == 1
    assert len(mark_landings(_with_player(_states_with_bounce(court), far), court)[1]) == 1
    # a player there only long before the bounce doesn't count
    assert len(mark_landings(_with_player(_states_with_bounce(court), (tx - 30, ty - 120, tx + 30, ty + 100),
                                          frames=range(0, 4)), court)[1]) == 1


def test_ball_that_blinks_out_at_the_floor_keeps_its_path():
    """Clip A, frame 191: the ball vanishes for 2 frames at the bounce, and a wrong
    candidate far away is all there is meanwhile. The path must wait and pick the ball up."""
    pts = [p for p in falling_then_rising() if p.frame not in (10, 11)]
    pts += [BallPoint(10, 1500, 300, 0.2), BallPoint(11, 1505, 302, 0.2)]
    out = bounces(pts)
    assert len(out) == 1 and out[0].touch_px[1] == pytest.approx(700, abs=5)


def test_wrong_object_seen_during_the_gap_gets_no_path():
    """A knee pad seen while the ball was missing must not carry on as a second path."""
    pts = [p for p in falling_then_rising() if p.frame not in (10, 11)]
    pts += [BallPoint(f, 1500 + 2 * f, 300 + (f % 3), 0.2) for f in range(10, 18)]  # the pad stays in view
    paths = link_track(pts)
    assert len(paths) == 1 and len(bounces(pts)) == 1


def test_a_slow_drift_is_not_a_bounce():
    """A path that creeps along a few pixels a frame (something at the edge of the picture)
    with one jump down and back is not a ball in play, even though the jump is big enough."""
    pts = [BallPoint(f, 40 + 4 * f, 330.0 if f == 6 else 300.0) for f in range(13)]
    assert bounces(pts) == []
    assert len(bounces(pts, min_speed_px=0)) == 1   # the check can be turned off


def test_real_bounces_are_fast_enough():
    out = bounces(falling_then_rising(fall=12.0, rise=8.0, dx=3.0))
    assert len(out) == 1
