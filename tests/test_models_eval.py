"""Registry and compare tool, using stand-in models (no model libraries needed)."""

from pathlib import Path

import numpy as np
import pytest

from vbcv.detections import Dets, read_labels_csv
from vbcv.evaluate import compare, iou, match
from vbcv.models import FAMILIES, load_detector, parse_spec, register

LABELS = Path(__file__).resolve().parents[1] / "examples" / "labels_example.csv"


@register("shifted", licence="test only", variants="pixels to shift every box")
def _shifted(variant, **_):
    """A deliberately worse 'model': the labels, moved sideways by N pixels."""
    dets, _, _ = read_labels_csv(LABELS)
    frames = [dets[f] for f in sorted(dets)]
    dx, state = float(variant), {"i": 0}

    def detect(image):
        d = frames[state["i"]]; state["i"] += 1
        return Dets(d.xyxy + [dx, 0, dx, 0], d.confidence, d.class_id, d.tracker_id, d.data)

    return detect


def test_spec_parsing():
    assert parse_spec("ultralytics:yolo26n.pt") == ("ultralytics", "yolo26n.pt")
    assert parse_spec("transformers:PekingU/rtdetr_r50vd") == ("transformers", "PekingU/rtdetr_r50vd")
    with pytest.raises(ValueError):
        parse_spec("yolo26n.pt")


def test_unknown_family_lists_known_ones():
    with pytest.raises(KeyError, match="ultralytics"):
        load_detector("nosuch:model")


def test_real_families_are_registered_with_licences():
    assert FAMILIES["ultralytics"].licence == "AGPL-3.0"
    assert FAMILIES["rfdetr"].licence.startswith("Apache-2.0")


def test_iou():
    a = np.array([[0, 0, 12, 12]]); b = np.array([[4, 0, 16, 12]])
    assert iou(a, b)[0, 0] == pytest.approx(0.5)


def test_match_players_and_ball():
    gt = [[0, 0, 40, 120], [100, 0, 140, 120]]
    assert match([[2, 0, 42, 120]], gt, "player") == (1, 0, 1)
    assert match([[0, 0, 8, 8]], [[3, 4, 11, 12]], "ball", ball_px=10) == (1, 0, 0)   # centres 5 px apart
    assert match([[0, 0, 8, 8]], [[30, 0, 38, 8]], "ball", ball_px=10) == (0, 1, 1)


def test_compare_ranks_models_on_the_same_frames():
    dets, _, _ = read_labels_csv(LABELS)
    frames = [(f, np.zeros((720, 1280, 3), np.uint8)) for f in sorted(dets)]
    rows = {r["model"]: r for r in compare([f"replay:{LABELS}", "shifted:30"], frames, dets)}
    perfect, worse = rows[f"replay:{LABELS}"], rows["shifted:30"]
    assert perfect["player_precision"] == 1.0 and perfect["ball_recall"] == 1.0
    assert worse["player_recall"] < 1.0 and worse["ball_recall"] == 0.0
    assert perfect["family"] == "replay" and worse["licence"] == "test only"
    assert isinstance(perfect["ms_per_frame"], float)


def test_rfdetr_loader_sends_rgb_and_finds_class_names(monkeypatch):
    """RF-DETR >= 1.9 moved its COCO names and wants RGB; frames from OpenCV are BGR."""
    import sys
    import types

    from vbcv.models import load_detector

    seen = {}

    class FakeDets:
        def __init__(self):
            self.class_id = np.array([1, 37]); self.data = {}

    class RFDETRNano:
        def predict(self, image, threshold=0.5):
            seen["pixel"] = tuple(image[0, 0]); seen["threshold"] = threshold
            return FakeDets()

    pkg = types.ModuleType("rfdetr"); pkg.RFDETRNano = RFDETRNano
    names = types.ModuleType("rfdetr.utilities.class_names"); names.COCO_CLASSES = {1: "person", 37: "sports ball"}
    for mod, obj in {"rfdetr": pkg, "rfdetr.utilities": types.ModuleType("rfdetr.utilities"),
                     "rfdetr.utilities.class_names": names}.items():
        monkeypatch.setitem(sys.modules, mod, obj)
    detect = load_detector("rfdetr:nano", conf=0.3)
    bgr = np.zeros((2, 2, 3), np.uint8); bgr[..., 0] = 255          # pure blue in OpenCV's BGR
    dets = detect(bgr)
    assert seen["pixel"] == (0, 0, 255) and seen["threshold"] == 0.3   # arrives as RGB blue
    assert list(dets.data["class_name"]) == ["person", "sports ball"]
