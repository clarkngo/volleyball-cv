"""Volleyball CV lab: shared building blocks.

The pipeline has fixed contracts so any model and any rule can be swapped in:

    any model --> Detections --> Court mapping --> FrameState --> Rules --> Calls
    (adapter)     (one format)   (pixels -> m)                    (one per member)

Rules only ever see :class:`FrameState`, never model code.
"""

from vbcv.court import Court
from vbcv.state import Ball, Call, FrameState, Player
from vbcv.build import build_state
from vbcv.rules.base import Rule
from vbcv.runner import run

__all__ = ["Ball", "Call", "Court", "FrameState", "Player", "Rule", "build_state", "run"]
