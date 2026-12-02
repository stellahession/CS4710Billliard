"""Chance node: execution noise, i.e. how a real player's shot differs from the plan.

A planned Shot(angle, power) is played as
    angle + Normal(0, aim_sigma)              (aim error, radians)
    power * (1 + Normal(0, power_sigma))      (relative power error, clamped to 0..1)
with the sigmas set by skill level (agent/config.py).

Common random numbers: the search draws one list of standard-normal pairs (z_aim, z_power)
and applies the SAME list to every candidate shot. So when two candidates are compared,
both were played with the same "wobbles" (e.g. try #3 is 0.4 sigma left and a bit soft for
both). The difference in their averages is then about the shots, not about luck, which
means fewer samples are needed for a fair comparison.

For the experiment runner (Stella): NOISE gives each skill's sigmas, and sample_shot() draws
one fresh, independent noisy version of a shot.
"""
from __future__ import annotations

import math
import random
from types import MappingProxyType

from agent.config import DEFAULT, AgentConfig, SkillProfile
from core.state import Shot

Draw = tuple[float, float]      # (z_aim, z_power): standard-normal values, not yet scaled


def sigmas(profile: SkillProfile) -> tuple[float, float]:
    """(aim sigma in radians, relative power sigma) for one skill profile."""
    return math.radians(profile.aim_sigma_deg), profile.power_sigma


# skill -> (aim sigma in radians, relative power sigma), from the default config.
NOISE = MappingProxyType({name: sigmas(p) for name, p in DEFAULT.skills.items()})


def make_rng(seed=None) -> random.Random:
    """The one random generator a recommend() call uses; the same seed gives the same result."""
    return random.Random(seed)


def draw(n: int, rng: random.Random) -> list[Draw]:
    """n standard-normal (z_aim, z_power) pairs, to be shared by every candidate."""
    return [(rng.gauss(0.0, 1.0), rng.gauss(0.0, 1.0)) for _ in range(n)]


def apply(shot: Shot, z: Draw, profile: SkillProfile) -> Shot:
    """The shot as actually played, given one draw and the player's skill."""
    aim_sigma, power_sigma = sigmas(profile)
    angle = shot.angle + z[0] * aim_sigma
    power = min(max(shot.power * (1 + z[1] * power_sigma), 0.0), 1.0)
    return Shot(angle=angle, power=power)


def sample_shot(shot: Shot, skill: str, rng: random.Random,
                config: AgentConfig = DEFAULT) -> Shot:
    """One independent noisy version of `shot` for `skill` (for experiments)."""
    return apply(shot, draw(1, rng)[0], config.skill(skill))
