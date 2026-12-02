import math
import time
from dataclasses import replace
from pathlib import Path

import pytest

from agent.config import DEFAULT
from agent.recommend import ghost_point, recommend
from agent.rules import legal_targets
from core.state import BALL_R, Ball, TableState

FIXTURES = Path(__file__).parent / "fixtures"
FAST = replace(DEFAULT, stage1_samples=4, stage2_keep=5, stage2_samples=8)


def fixture(name):
    return TableState.from_json((FIXTURES / f"{name}.json").read_text())


@pytest.mark.parametrize("name", ["straight_shot", "simple_cut"])
def test_fixtures_give_a_legal_recommendation_with_distinct_alternatives(name):
    state = fixture(name)
    rec = recommend(state, "Intermediate", seed=0, config=FAST)
    assert rec.target in legal_targets(state)
    assert 0 <= rec.success_prob <= 1 and rec.preview.paths
    keys = [(rec.target, rec.pocket)] + [(a.target, a.pocket) for a in rec.alternatives]
    assert len(keys) == len(set(keys)) and len(rec.alternatives) <= DEFAULT.n_alternatives


def test_same_seed_same_recommendation():
    state = fixture("simple_cut")
    a = recommend(state, "Beginner", seed=3, config=FAST)
    b = recommend(state, "Beginner", seed=3, config=FAST)
    assert (a.shot, a.expected_value, a.success_prob) == (b.shot, b.expected_value, b.success_prob)


def test_skill_name_and_bad_tables_are_clear_errors():
    state = fixture("simple_cut")
    with pytest.raises(ValueError, match="Unknown skill"):
        recommend(state, "expert")
    with pytest.raises(ValueError, match="cue ball"):
        recommend(TableState([Ball(1, 1.0, 0.5)]), "Beginner")
    with pytest.raises(ValueError, match="No legal target"):
        recommend(TableState([Ball(0, 1.0, 0.5)], "solids"), "Beginner")


def test_fully_blocked_table_still_recommends_a_legal_hit():
    # The only solid is boxed in by stripes, so no pot is makeable: fall back to hitting it.
    t = (1.5, 0.6)
    ring = [Ball(9 + i, t[0] + 2.05 * BALL_R * math.cos(a), t[1] + 2.05 * BALL_R * math.sin(a))
            for i, a in enumerate([k * math.pi / 3 for k in range(1, 6)])]
    state = TableState([Ball(0, 0.5, 0.6), Ball(3, *t), *ring], "solids")
    rec = recommend(state, "Advanced", seed=0, config=FAST)
    assert rec.target == 3


def test_ghost_point_is_two_radii_from_the_target():
    state = fixture("simple_cut")
    rec = recommend(state, "Advanced", seed=0, config=FAST)
    gx, gy = ghost_point(state, rec)
    t = next(b for b in state.balls if b.id == rec.target)
    assert math.hypot(gx - t.x, gy - t.y) == pytest.approx(2 * BALL_R)


def test_full_search_on_a_full_table_is_fast_enough():
    from app.tablegen import random_table
    state = random_table(7, 7, seed=0)
    start = time.perf_counter()
    recommend(state, "Advanced", seed=0)
    assert time.perf_counter() - start < 10


def test_plain_hit_goes_around_a_blocker_instead_of_fouling():
    # Stripe 9 sits right in front of the 8, so aiming straight at the 8 always fouls.
    state = TableState([Ball(0, 0.5, 0.6), Ball(9, 1.4, 0.6), Ball(8, 1.5, 0.6)], "solids")
    rec = recommend(state, "Advanced", seed=0, config=FAST)
    assert rec.target == 8 and rec.preview.first_contact == 8 and not rec.preview.scratch


def test_plain_hit_beats_a_pot_that_usually_fouls():
    from app.tablegen import random_table
    state = random_table(3, 3, seed=12)
    state.group = "solids"
    assert recommend(state, "Beginner", seed=0).expected_value > -0.5     # the best pot is about -1.4


def test_pot_that_would_drop_in_another_pocket_first_is_not_offered():
    from agent.candidates import makeable_pairs
    from app.tablegen import random_table
    state = random_table(7, 7, seed=2)
    pockets = {p.pocket for p in makeable_pairs(state, [6])}
    assert 4 in pockets and 3 not in pockets      # top-left is only reachable past the top side
