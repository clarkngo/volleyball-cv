"""Ball in / out on landing (FIVB 8.3 and 8.4).

This version trusts ``Ball.on_floor`` (from hand labels for now). The real work for the
rule's owner is replacing that with landing detection from the ball's trajectory, and
handling the ball's footprint: the ball is about 21 cm across, so a ball whose centre is
just outside the line can still touch it.
"""

from __future__ import annotations

from dataclasses import dataclass

from vbcv.court import LENGTH_M, WIDTH_M, is_in
from vbcv.state import Call, FrameState


@dataclass
class BallInOut:
    name: str = "ball_in_out"

    def reset(self) -> None:
        pass

    def update(self, state: FrameState) -> list[Call]:
        ball = state.ball
        if ball is None or not ball.on_floor or ball.court_m is None:
            return []
        x, y = ball.court_m
        inside = is_in((x, y))
        # Distance to the nearest boundary line (positive inside, negative outside).
        margin = min(x, LENGTH_M - x, y, WIDTH_M - y)
        return [Call(
            rule=self.name, frame=state.frame, time_s=state.time_s,
            verdict="in" if inside else "out",
            confidence=min(1.0, 0.5 + abs(margin) / 0.5),  # placeholder: close calls are less sure
            evidence={"ball_x_m": round(x, 3), "ball_y_m": round(y, 3), "margin_m": round(margin, 3)},
        )]
