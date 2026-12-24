"""WASB adapter: geometry, blobs and the 3-frame window, with a fake network (no torch)."""
import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from vbcv.models import FAMILIES  # noqa: E402
from vbcv.wasb import INPUT_H, INPUT_W, WasbBall, heat_blobs, input_transform  # noqa: E402


def test_transform_fits_1080p_and_720p():
    for w, h in [(1920, 1080), (1280, 720)]:
        m = input_transform(w, h)
        corners = m @ np.array([[0, 0, 1], [w, h, 1]], float).T
        assert np.allclose(corners.T, [[0, 0], [INPUT_W, INPUT_H]], atol=1e-3)


def test_heat_blobs_weighted_centre_and_threshold():
    heat = np.zeros((INPUT_H, INPUT_W), np.float32)
    heat[100, 200], heat[100, 201] = 0.9, 0.6
    heat[50, 50] = 0.4                      # below threshold
    blobs = heat_blobs(heat, 0.5)
    assert len(blobs) == 1
    x, y, peak = blobs[0]
    assert x == pytest.approx((200 * 0.9 + 201 * 0.6) / 1.5) and y == 100 and peak == pytest.approx(0.9)
    assert heat_blobs(np.zeros((4, 4), np.float32)) == []


def fake_net(calls):
    """Heat peak at the centre of the newest frame's bright dot."""
    def heatmaps(x):
        calls.append(x.shape)
        assert x.shape == (9, INPUT_H, INPUT_W)
        newest = x[6:9].sum(0)
        ys, xs = np.nonzero(newest > newest.max() - 0.5)
        heat = np.zeros((3, INPUT_H, INPUT_W), np.float32)
        heat[2, int(round(ys.mean())), int(round(xs.mean()))] = 0.95
        return heat
    return heatmaps


def frame_with_dot(x, y, w=1920, h=1080):
    img = np.zeros((h, w, 3), np.uint8)
    cv2.circle(img, (x, y), 12, (255, 255, 255), -1)
    return img


def test_detector_maps_back_to_image_pixels_and_draws_box():
    calls = []
    det = WasbBall(fake_net(calls))
    for x in (400, 500, 600):
        d = det(frame_with_dot(x, 300))
    assert len(calls) == 3                  # one pass per frame, padded from the first
    (x1, y1, x2, y2), = d.xyxy
    assert (x1 + x2) / 2 == pytest.approx(600, abs=4) and (y1 + y2) / 2 == pytest.approx(300, abs=4)
    assert y2 - y1 == pytest.approx(16)     # radius 8 px at 1080p
    assert d.data["class_name"][0] == "ball" and d.confidence[0] == pytest.approx(0.95)


def test_radius_scales_with_height_and_empty_heat_gives_no_ball():
    det = WasbBall(fake_net([]))
    (x1, y1, x2, y2), = det(frame_with_dot(300, 200, 1280, 720)).xyxy
    assert y2 - y1 == pytest.approx(16 * 720 / 1080)
    none = WasbBall(lambda x: np.zeros((3, INPUT_H, INPUT_W), np.float32))
    assert len(none(frame_with_dot(10, 10))) == 0


def test_registered_and_needs_its_code(monkeypatch, tmp_path):
    assert "wasb" in FAMILIES
    pytest.importorskip("torch")
    monkeypatch.delenv("VBCV_WASB_SRC", raising=False)
    with pytest.raises(FileNotFoundError, match="WASB-SBDT"):
        FAMILIES["wasb"].load(str(tmp_path / "w.pth.tar"))


def test_runner_merges_point_balls_with_yolo_people():
    sv = pytest.importorskip("supervision")
    from vbcv.detections import ball_point, to_supervision
    from vbcv.runner import merge

    people = sv.Detections(xyxy=np.array([[0, 0, 10, 20.0]]), confidence=np.array([0.9]), class_id=np.array([0]),
                           data={"class_name": np.array(["person"])})
    both = merge(people, to_supervision(ball_point(50, 50, 0.8)))
    assert list(both.data["class_name"]) == ["person", "ball"] and len(both.data["on_floor"]) == 2


def test_runner_merges_fields_with_several_values_per_box():
    """RF-DETR adds "source_shape" (height, width per box); YOLO's people don't have it."""
    sv = pytest.importorskip("supervision")
    from vbcv.runner import merge

    people = sv.Detections(xyxy=np.array([[0, 0, 10, 20.0]]), confidence=np.array([0.9]), class_id=np.array([0]),
                           data={"class_name": np.array(["person"])})
    ball = sv.Detections(xyxy=np.array([[40, 40, 50, 50.0], [60, 60, 70, 70.0]]), confidence=np.array([0.6, 0.3]),
                         class_id=np.array([37, 37]), data={"class_name": np.array(["sports ball"] * 2),
                                                            "source_shape": np.array([[720, 1280]] * 2)})
    if hasattr(ball, "metadata"):
        ball.metadata = {"source_image": "frame"}
    both = merge(people, ball)
    assert len(both) == 3 and both.data["source_shape"].shape == (3, 2)
