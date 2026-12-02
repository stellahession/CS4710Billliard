import math
import warnings

import pytest

from agent.candidates import makeable_pairs
from agent.config import DEFAULT
from agent.evaluate import evaluate, position_score, shot_ease
from agent.rules import judge, legal_targets
from core.state import POCKETS, Ball, Shot, ShotResult, TableState
from physics.simulate import simulate

ADV = DEFAULT.skill("Advanced")
BEG = DEFAULT.skill("Beginner")


def table(ids, group="solids"):
    """Balls spread out along y = 0.6; cue first."""
    return TableState([Ball(i, 0.3 + 0.15 * n, 0.6) for n, i in enumerate(ids)], group)


def result(before, potted=(), first=None, cue_xy=(1.0, 0.3), pocket_of=None):
    """A hand-made ShotResult: `potted` balls dropped (into pocket_of[id] or pocket 0)."""
    pocket_of = pocket_of or {}
    balls = []
    for b in before.balls:
        if b.id in potted:
            px, py = POCKETS[pocket_of.get(b.id, 0)]
            balls.append(Ball(b.id, float(px), float(py), True))
        elif b.id == 0:
            balls.append(Ball(0, *cue_xy))
        else:
            balls.append(Ball(b.id, b.x, b.y, b.pocketed))
    return ShotResult(TableState(balls, before.group), list(potted), first, 0 in potted)


# --- legal targets ------------------------------------------------------------------

def test_legal_targets_by_group():
    assert legal_targets(table([0, 1, 9, 8], "open")) == [1, 9]
    assert legal_targets(table([0, 1, 2, 9, 8], "solids")) == [1, 2]
    assert legal_targets(table([0, 9, 8], "solids")) == [8]
    assert legal_targets(table([0, 9, 8], "stripes")) == [9]
    assert legal_targets(table([0, 8], "open")) == [8]        # end of game, group unknown
    assert legal_targets(table([0], "open")) == []


# --- fouls, win/loss, turn ---------------------------------------------------------

def test_clean_pot_continues_the_turn():
    s = table([0, 1, 2, 9])
    out = judge(s, result(s, potted=[1], first=1), target=1, pocket=0)
    assert not out.foul and out.own_potted == 1 and out.turn_continues


def test_fouls():
    s = table([0, 1, 9])
    assert judge(s, result(s, potted=[0], first=1), 1, 0).foul_reason == "scratch"
    assert judge(s, result(s, first=None), 1, 0).foul_reason == "no contact"
    assert judge(s, result(s, first=9), 1, 0).foul_reason == "wrong first contact"


def test_eight_ball_win_and_losses():
    s = table([0, 8, 9], "solids")                         # solids cleared: the 8 is legal
    assert judge(s, result(s, [8], 8, pocket_of={8: 2}), 8, 2).win
    assert judge(s, result(s, [8], 8, pocket_of={8: 3}), 8, 2).loss       # wrong pocket
    assert judge(s, result(s, [8, 0], 8, pocket_of={8: 2}), 8, 2).loss    # scratch on the 8
    early = table([0, 1, 8], "solids")
    assert judge(early, result(early, [8], 1), 1, 0).loss                  # 8 too early


def test_open_table_takes_the_called_targets_group():
    s = table([0, 1, 9, 8], "open")
    out = judge(s, result(s, potted=[9], first=9), target=9, pocket=0)
    assert out.group_after == "stripes" and out.own_potted == 1 and out.turn_continues


# --- scoring -------------------------------------------------------------------------

def test_scores_follow_the_weights():
    s = table([0, 1, 2, 9])
    foul_and_pot = evaluate(s, result(s, potted=[1, 0], first=1), 1, 0, ADV)
    assert foul_and_pot.score == pytest.approx(DEFAULT.w_own_ball + DEFAULT.w_foul)
    assert not foul_and_pot.success
    miss = evaluate(s, result(s, first=1), 1, 0, ADV)
    assert miss.score == 0 and miss.position == 0 and not miss.success
    opp = evaluate(s, result(s, potted=[9], first=1), 1, 0, ADV)
    assert opp.score == pytest.approx(DEFAULT.w_opponent_ball)
    e8 = table([0, 8])
    assert evaluate(e8, result(e8, [8], 8, pocket_of={8: 2}), 8, 2, ADV).score == DEFAULT.w_win


def test_position_bonus_only_when_turn_continues_and_scales_with_skill():
    s = table([0, 1, 2, 9])
    r = result(s, potted=[1], first=1, cue_xy=(0.9, 0.45))
    adv, beg = evaluate(s, r, 1, 0, ADV), evaluate(s, r, 1, 0, BEG)
    assert adv.position > 0
    assert adv.score - 1 == pytest.approx(ADV.position_weight * adv.position)
    assert adv.score > beg.score


def test_shot_ease_and_position_range():
    assert shot_ease(0, 0) == 1
    assert shot_ease(0, 1) > shot_ease(0, 2) > 0
    assert shot_ease(0, 1) > shot_ease(60, 1)
    assert shot_ease(0, DEFAULT.position_max_dist) == 0
    near = TableState([Ball(0, 2.2, 0.35), Ball(3, 2.35, 0.2)], "solids")   # short, straight-ish
    far = TableState([Ball(0, 0.3, 1.0), Ball(3, 2.35, 0.2)], "solids")
    assert 0 <= position_score(far) < position_score(near) <= 1


def test_more_options_raise_position():
    one = TableState([Ball(0, 1.27, 0.635), Ball(3, 1.9, 0.3)], "solids")
    three = TableState(one.balls + [Ball(4, 0.6, 0.3), Ball(5, 0.6, 1.0)], "solids")
    assert position_score(three) > position_score(one)


def test_real_simulated_straight_shot_scores_as_success():
    s = TableState([Ball(0, 0.5, 0.5), Ball(3, 1.0, 0.8), Ball(4, 2.0, 0.3)], "solids")
    pair = min(makeable_pairs(s, [3]), key=lambda p: p.cut_deg)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = simulate(s, Shot(pair.angle, pair.base_power * 1.6))
    ev = evaluate(s, r, 3, pair.pocket, ADV)
    assert ev.success and ev.score >= DEFAULT.w_own_ball
