"""Set-up errors: the shot before an opponent's winner that handed it to them (Jan 1 2027).

John's rules: the winner is hit near the kitchen, almost always out of the air and mostly overhand, from a ball several
feet above the net. His yes/no answers on 64 winners from 6 games (15 yes) set the numbers and added one thing: a high
ball on its way down into the kitchen, like a drop the other team reaches over and volleys, is not one. On all 79
winners he answered (18 yes), with each game held out of choosing the numbers, this finds 11 of the 18 and marks 2 of
the 61 others. IMG_4793 was answered after the numbers were set: 1 of its 3 found, none of its 12 others marked. A
learned check on the same readings was worse. Most misses are balls that were lower, or lost from sight when hit.

infer.build_rally marks every hit that was handed to its hitter (shot "handed"). When that hit wins the rally the
ending gets "setupError", also when the review corrects the ending to that winner (engine/endings.js).
"""
from __future__ import annotations

from .shottype import behind

HIGH = 5.2   # feet up the winner was hit from, about 2 above the net
NEAR = 10.0  # feet behind the kitchen line: an overhand often starts a few steps back
SHORT = 3.0  # feet past the kitchen line: a ball that would have come down shorter was a good drop or dink
FLAT = 5.0   # degrees: the winner is hit level or down, not lifted


def is_setup(before: dict, winner: dict) -> bool:
    """Whether shot `before` set up the winner after it. Both as infer.build_rally has them: {"hitter", "spots", "flight"}."""
    f, w = before.get("flight") or {}, winner.get("flight") or {}
    back = behind((winner.get("spots") or {}).get(winner["hitter"]))
    return (w.get("met", 0) >= HIGH and back is not None and back <= NEAR and not f.get("bounced")
            and f.get("deep", SHORT) >= SHORT and w.get("rise", FLAT) <= FLAT)
