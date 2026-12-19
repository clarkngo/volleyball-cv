"""Made-up frames in court metres: no model or court calibration needed."""

from vbcv.rules.center_line import CenterLineFault
from vbcv.state import FrameState, Player


def frame(n, *players):
    return FrameState(frame=n, time_s=n / 30, players=tuple(
        Player(track_id=tid, box_px=(0, 0, 1, 1), feet_px=(0, 0), feet_m=(x, y)) for tid, x, y in players))


def run(rule, xs, y=4.5, tid=1):
    calls = []
    for n, x in enumerate(xs):
        calls += rule.update(frame(n, (tid, x, y)))
    return calls


SETTLE = [8.0] * 5  # frames on the near side so the rule learns the player's side


def test_foot_fully_past_line_is_a_fault():
    calls = run(CenterLineFault(), SETTLE + [9.30, 9.32])
    assert [c.verdict for c in calls] == ["fault"]
    assert calls[0].frame == 6 and calls[0].evidence["side"] == "near"


def test_foot_on_the_line_is_allowed():
    assert run(CenterLineFault(), SETTLE + [9.05, 9.10, 9.12, 9.10]) == []


def test_one_frame_jitter_is_ignored():
    assert run(CenterLineFault(), SETTLE + [9.40, 8.9, 9.40, 8.9]) == []


def test_one_call_per_crossing_then_rearms():
    calls = run(CenterLineFault(), SETTLE + [9.3, 9.3, 9.3, 8.5, 9.3, 9.3])
    assert [c.frame for c in calls] == [6, 10]


def test_far_side_player_crossing_towards_camera():
    calls = run(CenterLineFault(), [10.0] * 5 + [8.7, 8.7])
    assert len(calls) == 1 and calls[0].evidence["side"] == "far"


def test_crossing_outside_the_sidelines_is_allowed():
    assert run(CenterLineFault(), SETTLE + [9.5, 9.5], y=9.6) == []


def test_players_without_track_id_are_skipped():
    rule = CenterLineFault()
    out = []
    for n in range(8):
        out += rule.update(frame(n, (None, 9.5, 4.5)))
    assert out == []


def test_far_jumps_are_tracking_errors_not_faults():
    """An id that suddenly sits 4 m into the other court was swapped, not a foot fault."""
    assert run(CenterLineFault(), SETTLE + [13.2, 13.2, 13.2]) == []
