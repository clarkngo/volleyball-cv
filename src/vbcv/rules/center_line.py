"""Centre-line foot fault (FIVB 11.2.2.1). Worked example for the rule interface.

The rule: a player may touch the opponent's court with a foot only if part of that foot
stays in contact with, or directly above, the centre line. A foot entirely past the line
is a fault. Past the sidelines (the free zone) crossing is allowed, so only 0 <= Y <= 9
counts.

How this version decides:
- A player's side is where their feet were in their first few tracked frames.
- A box's bottom-centre stands for the foot's centre. The whole foot is past the line when
  that point is more than half a foot length beyond the line's far edge.
- The foot must stay past the line for ``min_frames`` frames, to ignore one-frame jitter.
- One call per player per crossing: it re-arms once they come back.

Known limits (good first improvements):
- Camera position matters most. From behind an end line, one pixel at the net covers about
  5 cm of floor along the court, and box bottoms wobble by 5-10 px, so calls within ~0.5 m
  of the line are noise. Judge this rule from a side camera level with the net.
- Sides come from early positions; an id swapped with an opposing player at the net breaks
  this. Team from jersey colour would be sturdier.
- A jumping player's box bottom is in the air, so the floor mapping is wrong. Pose
  keypoints (ankles) and a "feet on floor" check would fix this.
- Box bottom-centre is between the two feet; pose would give each foot separately.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from vbcv.court import CENTER_X_M, LINE_WIDTH_M, WIDTH_M, side_of
from vbcv.state import Call, FrameState

FOOT_HALF_LENGTH_M = 0.13  # about half an adult shoe


@dataclass
class CenterLineFault:
    name: str = "center_line"
    min_frames: int = 2
    side_frames: int = 5          # frames used to decide which side a player belongs to
    foot_half_length_m: float = FOOT_HALF_LENGTH_M
    max_past_m: float = 1.0       # farther than this is a tracking error (an id swapped with an
                                  # opposing player at the net), not a foot fault
    _seen: dict[int, list[str]] = field(default_factory=dict, repr=False)
    _streak: dict[int, int] = field(default_factory=dict, repr=False)
    _called: set[int] = field(default_factory=set, repr=False)

    @property
    def limit_m(self) -> float:
        """How far past the centre-line axis the foot centre must be for the whole foot to be past the line."""
        return LINE_WIDTH_M / 2 + self.foot_half_length_m

    def reset(self) -> None:
        self._seen.clear(); self._streak.clear(); self._called.clear()

    def _side(self, tid: int, x_m: float, y_m: float) -> str | None:
        history = self._seen.setdefault(tid, [])
        if len(history) < self.side_frames:
            history.append(side_of((x_m, y_m)))
        if len(history) < self.side_frames:
            return None
        return max(set(history), key=history.count)

    def update(self, state: FrameState) -> list[Call]:
        calls: list[Call] = []
        for p in state.players:
            if p.track_id is None or p.feet_m is None:
                continue
            x, y = p.feet_m
            side = p.side or self._side(p.track_id, x, y)
            if side is None:
                continue
            past = (x - CENTER_X_M) if side == "near" else (CENTER_X_M - x)
            beyond = self.limit_m < past <= self.max_past_m and 0.0 <= y <= WIDTH_M
            if not beyond:
                self._streak[p.track_id] = 0
                self._called.discard(p.track_id)
                continue
            self._streak[p.track_id] = self._streak.get(p.track_id, 0) + 1
            if self._streak[p.track_id] >= self.min_frames and p.track_id not in self._called:
                self._called.add(p.track_id)
                excess = past - self.limit_m
                calls.append(Call(
                    rule=self.name, frame=state.frame, time_s=state.time_s, verdict="fault",
                    confidence=min(1.0, 0.5 + excess / 0.5),  # placeholder: farther past = surer
                    evidence={"track_id": p.track_id, "side": side, "feet_x_m": round(x, 3),
                              "feet_y_m": round(y, 3), "past_axis_m": round(past, 3),
                              "limit_m": round(self.limit_m, 3)},
                ))
        return calls
