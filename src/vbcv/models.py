"""Load any detector by name: ``family:variant``.

One naming scheme covers both kinds of comparison:

- **different brands**: ``ultralytics:yolo26n.pt`` vs ``rfdetr:nano`` vs
  ``transformers:PekingU/rtdetr_r50vd``
- **sizes in one family**: ``ultralytics:yolo26n.pt``, ``ultralytics:yolo26s.pt``,
  ``ultralytics:yolo26m.pt`` …, or ``rfdetr:nano``, ``rfdetr:small``, ``rfdetr:base`` …

Every loader returns a :data:`~vbcv.detections.Detector`: ``image -> sv.Detections``-like,
so rules and the compare tool never know which model ran.

Adding a family: write ``def load(variant, **kw) -> Detector`` and decorate it with
``@register("name", licence="…")``. The real-model loaders need their libraries installed
(``pip install supervision ultralytics`` / ``rfdetr`` / ``transformers torch``) and have not
been run in this repo yet.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

from vbcv.detections import Detector, Dets, read_labels_csv


@dataclass(frozen=True)
class Family:
    name: str
    load: Callable[..., Detector]
    licence: str
    variants: str  # examples, for help text


FAMILIES: dict[str, Family] = {}


def register(name: str, *, licence: str, variants: str = ""):
    def deco(fn: Callable[..., Detector]) -> Callable[..., Detector]:
        FAMILIES[name] = Family(name, fn, licence, variants)
        return fn
    return deco


def parse_spec(spec: str) -> tuple[str, str]:
    family, sep, variant = spec.partition(":")
    if not sep or not family or not variant:
        raise ValueError(f"model spec must be 'family:variant', got {spec!r}")
    return family, variant


def load_detector(spec: str, **kwargs: Any) -> Detector:
    """``load_detector("ultralytics:yolo26s.pt", conf=0.3)``."""
    family, variant = parse_spec(spec)
    if family not in FAMILIES:
        raise KeyError(f"unknown model family {family!r}; known: {', '.join(sorted(FAMILIES))}")
    return FAMILIES[family].load(variant, **kwargs)


def licence_of(spec: str) -> str:
    family, _ = parse_spec(spec)
    return FAMILIES[family].licence if family in FAMILIES else "unknown"


# ---------------------------------------------------------------- real model families

@register("ultralytics", licence="AGPL-3.0", variants="yolo26n.pt … yolo26x.pt, yolo11s.pt, yolov8m.pt, or your own .pt")
def _ultralytics(variant: str, conf: float = 0.25, imgsz: int | None = None, **_: Any) -> Detector:
    from vbcv.detections import ultralytics_detector

    return ultralytics_detector(variant, conf=conf, imgsz=imgsz)


RFDETR_CLASSES = {"nano": "RFDETRNano", "small": "RFDETRSmall", "medium": "RFDETRMedium",
                  "base": "RFDETRBase", "large": "RFDETRLarge"}


def _rfdetr_coco_names() -> dict[int, str]:
    """RF-DETR's COCO class names; their module moved in rfdetr 1.9."""
    for mod in ("rfdetr.utilities.class_names", "rfdetr.assets.coco_classes", "rfdetr.util.coco_classes"):
        try:
            return __import__(mod, fromlist=["COCO_CLASSES"]).COCO_CLASSES
        except (ImportError, AttributeError):
            continue
    raise ValueError("pass names={class_id: name} for this rfdetr version")


@register("rfdetr", licence="Apache-2.0 (nano–large); check larger sizes", variants=", ".join(RFDETR_CLASSES))
def _rfdetr(variant: str, conf: float = 0.5, names: dict[int, str] | None = None, **_: Any) -> Detector:
    import rfdetr

    cls_name = RFDETR_CLASSES.get(variant.lower(), variant)
    model_cls = getattr(rfdetr, cls_name, None)
    if model_cls is None:
        have = [n for n in dir(rfdetr) if n.startswith("RFDETR")]
        raise ValueError(f"rfdetr has no {cls_name}; this install offers {have}")
    model = model_cls()
    if names is None:
        names = _rfdetr_coco_names()

    def detect(image: np.ndarray):
        dets = model.predict(np.ascontiguousarray(image[..., ::-1]), threshold=conf)  # RF-DETR wants RGB; frames are BGR
        dets.data["class_name"] = np.array([names[int(i)] for i in dets.class_id], dtype=object)
        return dets

    return detect


@register("transformers", licence="depends on the model card", variants="any Hugging Face object-detection id, e.g. PekingU/rtdetr_r50vd")
def _transformers(variant: str, conf: float = 0.5, **_: Any) -> Detector:
    import supervision as sv
    import torch
    from transformers import AutoImageProcessor, AutoModelForObjectDetection

    processor = AutoImageProcessor.from_pretrained(variant)
    model = AutoModelForObjectDetection.from_pretrained(variant).eval()

    def detect(image: np.ndarray):
        rgb = image[..., ::-1]  # OpenCV frames are BGR
        inputs = processor(images=rgb, return_tensors="pt")
        with torch.no_grad():
            outputs = model(**inputs)
        result = processor.post_process_object_detection(
            outputs, target_sizes=[image.shape[:2]], threshold=conf)[0]
        return sv.Detections.from_transformers(result, id2label=model.config.id2label)

    return detect


@register("wasb", licence="MIT (WASB-SBDT code and weights)", variants="path to wasb_volleyball_best.pth.tar")
def _wasb(variant: str, **kw: Any) -> Detector:
    """Ball only, 3 frames at a time. Needs WASB-SBDT's code: see vbcv.wasb."""
    from vbcv.wasb import _loader

    return _loader(variant, **kw)


# ---------------------------------------------------------------- stand-ins (no install needed)

@register("replay", licence="n/a (labels)", variants="path to a labels CSV")
def _replay(variant: str, **_: Any) -> Detector:
    """Returns the labels for each frame in turn: a perfect 'model' for testing rules and tools."""
    dets, _, _ = read_labels_csv(variant)
    frames = [dets[f] for f in sorted(dets)]
    state = {"i": 0}

    def detect(image: np.ndarray):
        i = state["i"]; state["i"] += 1
        return frames[i] if i < len(frames) else Dets.empty()

    return detect
