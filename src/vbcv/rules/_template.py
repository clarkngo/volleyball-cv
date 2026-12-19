"""Copy this file to start a new rule: ``cp _template.py my_rule.py``.

Checklist for a rule owner:
1. Name the FIVB rule and number in this docstring, in plain words.
2. Say what the rule needs from FrameState (players? ball? an event like "serve"?).
3. Implement ``update``; keep history on ``self``; return Calls with evidence.
4. Add ``tests/test_<rule>.py`` with made-up frames: one clear fault, one clear non-fault,
   one borderline case.
5. Register it in ``vbcv/rules/__init__.py`` (RULES) so the runner can use it.
6. List known limits at the bottom of this docstring.
"""

from __future__ import annotations

from dataclasses import dataclass

from vbcv.state import Call, FrameState


@dataclass
class MyRule:
    name: str = "my_rule"

    def reset(self) -> None:
        pass

    def update(self, state: FrameState) -> list[Call]:
        # Example: react to a labeled event.
        if state.extra.get("event") == "serve":
            return [Call(rule=self.name, frame=state.frame, time_s=state.time_s,
                         verdict="seen_serve", confidence=1.0, evidence={})]
        return []
