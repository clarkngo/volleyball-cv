import pytest

from vbcv.court import Court, is_in, side_of

CORNERS = {"near_left": (120, 690), "near_right": (1160, 690), "far_right": (850, 170), "far_left": (430, 170)}


@pytest.fixture
def court():
    return Court(CORNERS)


def test_corners_map_to_court_corners(court):
    assert court.to_court((120, 690)) == pytest.approx((0, 0), abs=1e-6)
    assert court.to_court((850, 170)) == pytest.approx((18, 9), abs=1e-6)


@pytest.mark.parametrize("pt", [(4.5, 4.5), (9, 0), (17.9, 8.1), (12.3, 2.2)])
def test_round_trip(court, pt):
    assert court.to_court(court.to_image(pt)) == pytest.approx(pt, abs=1e-6)


def test_pixels_cover_more_floor_far_from_camera(court):
    near = court.metres_per_pixel(court.to_image((2, 4.5)))
    far = court.metres_per_pixel(court.to_image((16, 4.5)))
    assert far > 2 * near


@pytest.mark.parametrize("pt,expected", [((0, 0), True), ((18, 9), True), ((9, 4.5), True),
                                         ((18.01, 4), False), ((5, -0.02), False)])
def test_lines_are_in(pt, expected):
    assert is_in(pt) is expected


def test_side_of():
    assert side_of((8.9, 3)) == "near" and side_of((9.1, 3)) == "far"


def test_missing_corner_is_an_error():
    with pytest.raises(ValueError):
        Court({k: v for k, v in CORNERS.items() if k != "far_left"})
