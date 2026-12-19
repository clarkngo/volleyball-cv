"""The one interface every rule implements."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from vbcv.state import Call, FrameState


@runtime_checkable
class Rule(Protocol):
    """A rule sees frames in order and returns calls as they happen.

    - ``update`` is called once per frame, in order. Keep any history you need on ``self``.
    - Return an empty list on most frames; return a :class:`Call` when the rule decides.
    - Never import model code: everything you need is in :class:`FrameState`. If it isn't,
      add a field there so every rule benefits.
    - ``reset`` clears history between clips or rallies.
    """

    name: str

    def update(self, state: FrameState) -> list[Call]: ...

    def reset(self) -> None: ...
