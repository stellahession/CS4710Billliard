import math
import warnings

import pytest

from agent.candidates import (cut_angle_deg, dist_to_segment, estimate_power, generate,
                              ghost_ball, makeable_pairs, opening_edges, pocket_aim_point)
from agent.config import DEFAULT
from core.state import BALL_R, Ball, TableState
from physics.simulate import simulate

BOTTOM_RIGHT = 2


def straight_in_table(extra=()):
    """Cue, target and the bottom-right pocket on one line: a dead straight shot."""
    aim = pocket_aim_point(BOTTOM_RIGHT)
    tx, ty = 2.0, 0.5
    ux, uy = aim[0] - tx, aim[1] - ty
    n = math.hypot(ux, uy)
    cue = Ball(0, tx - 0.8 * ux / n, ty - 0.8 * uy / n)
    return TableState([cue, Ball(3, tx, ty), *extra], group="solids")


def test_ghost_ball_is_two_radii_behind_target_on_the_pocket_line():
    gx, gy = ghost_ball((1.0, 0.5), (2.0, 0.5))
    assert gx == pytest.approx(1.0 - 2 * BALL_R) and gy == pytest.approx(0.5)


def test_cut_angle_straight_and_right_angle():
    assert cut_angle_deg((0, 0), (1, 0), (1.05, 0), (2, 0)) == pytest.approx(0)
    assert cut_angle_deg((0, 0), (1, 0), (1, 0.05), (1, 2)) == pytest.approx(90)


def test_dist_to_segment_clamps_to_the_ends():
    assert dist_to_segment((0.5, 1), (0, 0), (1, 0)) == pytest.approx(1)
    assert dist_to_segment((2, 0), (0, 0), (1, 0)) == pytest.approx(1)


def test_power_grows_with_distance_and_cut():
    assert estimate_power(1.0, 1.0, 0) > estimate_power(0.5, 0.5, 0)
    assert estimate_power(1.0, 1.0, 60) > estimate_power(1.0, 1.0, 0)


def test_straight_shot_is_found_with_zero_cut_and_pots_noise_free():
    state = straight_in_table()
    pair = next(p for p in makeable_pairs(state, [3]) if p.pocket == BOTTOM_RIGHT)
    assert pair.cut_deg == pytest.approx(0, abs=1e-6)
    from core.state import Shot
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = simulate(state, Shot(pair.angle, pair.base_power * 1.2))
    assert result.first_contact == 3 and 3 in result.pocketed and not result.scratch


def test_ball_on_the_cue_path_blocks_the_pair():
    state = straight_in_table()
    cue, target = state.balls[0], state.balls[1]
    blocker = Ball(5, (cue.x + target.x) / 2, (cue.y + target.y) / 2)
    pockets = {p.pocket for p in makeable_pairs(straight_in_table([blocker]), [3])}
    assert BOTTOM_RIGHT not in pockets


def test_ball_on_the_object_path_blocks_the_pair():
    state = straight_in_table()
    target, aim = state.balls[1], pocket_aim_point(BOTTOM_RIGHT)
    blocker = Ball(5, (target.x + aim[0]) / 2, (target.y + aim[1]) / 2)
    pockets = {p.pocket for p in makeable_pairs(straight_in_table([blocker]), [3])}
    assert BOTTOM_RIGHT not in pockets


def test_cut_filter_and_only_listed_targets():
    state = straight_in_table([Ball(9, 1.0, 1.0)])
    pairs = makeable_pairs(state, [3])
    assert pairs and all(p.cut_deg < DEFAULT.max_cut_deg for p in pairs)
    assert {p.target for p in pairs} == {3}


def test_generate_expands_each_pair_and_keeps_power_in_range():
    state = straight_in_table()
    pairs = makeable_pairs(state, [3])
    cands = generate(state, [3])
    per_pair = 3 * len(DEFAULT.power_multipliers)
    assert len(pairs) * len(DEFAULT.power_multipliers) <= len(cands) <= len(pairs) * per_pair
    assert all(DEFAULT.min_power <= c.shot.power <= DEFAULT.max_power for c in cands)


def test_pocket_offsets_stay_in_the_mouth_and_still_pot_noise_free():
    state = straight_in_table()
    cands = [c for c in generate(state, [3]) if c.pair.pocket == BOTTOM_RIGHT and c.power_mult == 1.6]
    offsets = sorted(c.pocket_offset for c in cands)
    assert len(offsets) == 3 and offsets[0] < 0 == offsets[1] < offsets[2]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for c in cands:
            result = simulate(state, c.shot)
            assert 3 in result.pocketed and not result.scratch, c.pocket_offset


def test_corner_opening_is_narrower_than_side_opening():
    target = (1.0, 0.6)
    lo_c, hi_c = opening_edges(target, pocket_aim_point(0), 0)
    lo_s, hi_s = opening_edges(target, pocket_aim_point(1), 1)
    assert lo_c < 0 < hi_c and lo_s < 0 < hi_s
    assert hi_c - lo_c < hi_s - lo_s


def test_offsets_can_be_turned_off():
    from dataclasses import replace
    state = straight_in_table()
    cands = generate(state, [3], replace(DEFAULT, pocket_offset_frac=0))
    assert {c.pocket_offset for c in cands} == {0.0}
