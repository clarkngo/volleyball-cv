"""Rules. Each module holds one FIVB rule and one owner.

Add new rules to RULES so ``vbcv-run --rules name1,name2`` can find them.
"""

from vbcv.rules.ball_in_out import BallInOut
from vbcv.rules.base import Rule
from vbcv.rules.center_line import CenterLineFault

RULES = {
    "center_line": CenterLineFault,
    "ball_in_out": BallInOut,
}

__all__ = ["RULES", "BallInOut", "CenterLineFault", "Rule"]
