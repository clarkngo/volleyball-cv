"""Bounce finding on made-up ball paths."""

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
