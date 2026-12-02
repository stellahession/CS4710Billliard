"""8-ball rules the agent needs: which balls may be hit first, and how a shot turned out.

Simplified 8-ball (to state in the slides): no ball-in-hand after a foul, no "a ball must
reach a rail after contact" rule, no break rules. The shooter's group is TableState.group
("solids" | "stripes" | "open"); "open" means no group has been assigned yet.

Rules used:
  - Legal first contact: on an open table any object ball except the 8; otherwise any ball
    of your group; once your group is cleared (or, on an open table, once no solids or
    stripes are left), only the 8.
  - Foul: scratch (cue pocketed), no ball hit, or the first ball hit was not legal.
  - The 8: pocketed legally (it was your legal target, no foul, in the called pocket) = win.
    Pocketed any other way (too early, with a foul, wrong pocket) = loss.
  - Open table: you take the group of the called target if it drops, otherwise the group
    of the balls that dropped (if only one group did).
  - Your turn continues if you pocketed one of your own balls without a foul.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from core.state import POCKETS, ShotResult, TableState

SOLIDS = frozenset(range(1, 8))
STRIPES = frozenset(range(9, 16))
EIGHT = 8


def group_of(ball_id: int) -> str | None:
    """'solids', 'stripes', or None for the cue ball and the 8."""
    if ball_id in SOLIDS:
        return "solids"
    if ball_id in STRIPES:
        return "stripes"
    return None


def other_group(group: str) -> str:
    return "stripes" if group == "solids" else "solids"


def on_table(state: TableState) -> set[int]:
    return {b.id for b in state.balls if not b.pocketed}


def legal_targets(state: TableState) -> list[int]:
    """Ball ids the shooter may hit first, in id order."""
    live = on_table(state) - {0}
    if state.group == "open":
        # Normally the 8 isn't legal on an open table. But if no solids or stripes are left
        # (e.g. a screenshot near the end of a game: vision always reports "open"), the 8 is
        # the only ball left to play.
        return sorted(live - {EIGHT}) or ([EIGHT] if EIGHT in live else [])
    own = live & (SOLIDS if state.group == "solids" else STRIPES)
    if own:
        return sorted(own)
    return [EIGHT] if EIGHT in live else []


@dataclass(frozen=True)
class Outcome:
    """What one simulated shot meant under the rules."""
    foul: bool
    foul_reason: str | None       # "scratch" | "no contact" | "wrong first contact"
    win: bool
    loss: bool
    own_potted: int               # balls of the shooter's group (after any assignment)
    opponent_potted: int
    target_potted: bool
    group_after: str              # shooter's group after the shot ("open" if still open)
    turn_continues: bool


def pocket_of(result: ShotResult, ball_id: int) -> int | None:
    """Which pocket a pocketed ball went into. Physics leaves it at that pocket's point."""
    ball = next((b for b in result.final.balls if b.id == ball_id), None)
    if ball is None or not ball.pocketed:
        return None
    return min(range(len(POCKETS)),
               key=lambda k: math.hypot(ball.x - POCKETS[k][0], ball.y - POCKETS[k][1]))


def judge(before: TableState, result: ShotResult, target: int, pocket: int) -> Outcome:
    """Apply the rules to a simulated shot aimed at `target` into `pocket`."""
    legal = legal_targets(before)
    potted = set(result.pocketed)

    if result.scratch:
        foul_reason = "scratch"
    elif result.first_contact is None:
        foul_reason = "no contact"
    elif result.first_contact not in legal:
        foul_reason = "wrong first contact"
    else:
        foul_reason = None
    foul = foul_reason is not None

    # Group: fixed, or assigned now on an open table.
    group = before.group
    if group == "open" and not foul:
        if target in potted and group_of(target):
            group = group_of(target)
        else:
            dropped = {group_of(b) for b in potted} - {None}
            if len(dropped) == 1:
                group = dropped.pop()
    # For counting on a still-open table, "own" means the called target's group.
    count_as = group if group != "open" else (group_of(target) or "solids")
    own_set = SOLIDS if count_as == "solids" else STRIPES
    own_potted = len(potted & own_set)
    opponent_potted = len(potted & (STRIPES if count_as == "solids" else SOLIDS))

    win = loss = False
    if EIGHT in potted:
        legal_eight = (legal == [EIGHT] and target == EIGHT and not foul
                       and pocket_of(result, EIGHT) == pocket)
        win, loss = legal_eight, not legal_eight

    target_potted = target in potted
    turn_continues = not foul and not (win or loss) and own_potted > 0
    return Outcome(foul=foul, foul_reason=foul_reason, win=win, loss=loss,
                   own_potted=own_potted, opponent_potted=opponent_potted,
                   target_potted=target_potted, group_after=group,
                   turn_continues=turn_continues)
