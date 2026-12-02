import math
import statistics

import pytest

from agent.config import DEFAULT, noise_free
from agent.noise import NOISE, apply, draw, make_rng, sample_shot
from core.state import Shot

SHOT = Shot(angle=0.3, power=0.2)


def test_noise_table_matches_config_in_radians():
    assert set(NOISE) == {"Beginner", "Intermediate", "Advanced"}
    aim, power = NOISE["Beginner"]
    assert aim == pytest.approx(math.radians(1.5)) and power == pytest.approx(0.15)


def test_same_seed_same_draws_and_different_seed_differs():
    assert draw(5, make_rng(7)) == draw(5, make_rng(7))
    assert draw(5, make_rng(7)) != draw(5, make_rng(8))


def test_zero_draw_or_zero_sigma_leaves_shot_unchanged():
    assert apply(SHOT, (0.0, 0.0), DEFAULT.skill("Beginner")) == SHOT
    planner = noise_free().skill("Beginner")
    assert apply(SHOT, (2.0, -1.5), planner) == SHOT


def test_same_draw_moves_every_shot_by_the_same_aim_error():
    z, prof = (1.0, 0.0), DEFAULT.skill("Intermediate")
    other = Shot(angle=2.0, power=0.5)
    assert apply(SHOT, z, prof).angle - SHOT.angle == pytest.approx(apply(other, z, prof).angle - other.angle)


def test_power_is_clamped():
    prof = DEFAULT.skill("Beginner")
    assert apply(Shot(0, 0.95), (0, 10), prof).power == 1.0
    assert apply(Shot(0, 0.1), (0, -10), prof).power == 0.0


@pytest.mark.parametrize("skill", ["Beginner", "Intermediate", "Advanced"])
def test_sampled_spread_matches_sigma(skill):
    rng = make_rng(0)
    shots = [sample_shot(SHOT, skill, rng) for _ in range(4000)]
    aim_sigma, power_sigma = NOISE[skill]
    assert statistics.stdev(s.angle for s in shots) == pytest.approx(aim_sigma, rel=0.1)
    assert statistics.stdev(s.power / SHOT.power for s in shots) == pytest.approx(power_sigma, rel=0.1)
