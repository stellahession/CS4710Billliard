"""Every tunable number the agent uses, in one place.

recommend(state, skill, seed=None, config=None) uses DEFAULT unless given another config.
To try a variation (experiments, baselines, tests), copy DEFAULT with dataclasses.replace:

    from dataclasses import replace
    from agent.config import DEFAULT, noise_free
    fast = replace(DEFAULT, stage1_samples=4, stage2_samples=20)
    planner = noise_free(DEFAULT)          # sigma = 0 for every skill

Physics constants (V_MAX, DECEL, E_BALL, ...) are NOT copied here. Agent code reads them
as params.NAME at call time, so Todd retuning physics/params.py never needs a change here.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import Mapping

SKILL_NAMES = ("Beginner", "Intermediate", "Advanced")


@dataclass(frozen=True)
class SkillProfile:
    """How well a player of one skill level executes a shot, and how much they gain from position.

    aim_sigma_deg   std. dev. of the aim error, degrees (converted to radians when sampling)
    power_sigma     std. dev. of the relative power error: power * (1 + Normal(0, power_sigma))
    position_weight multiplies the 0-1 "easiest next shot" bonus. Beginners can't reliably use a
                    good leave, so it is worth less to them.
    """
    aim_sigma_deg: float
    power_sigma: float
    position_weight: float


# Starting guesses from the project plan, to tune and state as assumptions in the slides.
_SKILLS = {
    "Beginner":     SkillProfile(aim_sigma_deg=1.5,  power_sigma=0.15, position_weight=0.2),
    "Intermediate": SkillProfile(aim_sigma_deg=0.75, power_sigma=0.08, position_weight=0.35),
    "Advanced":     SkillProfile(aim_sigma_deg=0.25, power_sigma=0.04, position_weight=0.5),
}


@dataclass(frozen=True)
class AgentConfig:
    # --- Chance node: execution noise per skill --------------------------------------------
    skills: Mapping[str, SkillProfile] = field(default_factory=lambda: MappingProxyType(dict(_SKILLS)))

    # --- Leaf evaluation: scores relative to +1 per own ball ---------------------------------
    w_own_ball: float = 1.0           # each of the shooter's balls pocketed (legally)
    w_opponent_ball: float = -0.5     # each opponent ball pocketed (helps them, ends nothing)
    w_win: float = 10.0               # legally pocketing the 8 with the group cleared
    w_loss: float = -10.0             # 8 pocketed early, or scratch on the 8
    w_foul: float = -2.0              # scratch, wrong first contact, or no contact at all
                                      # (own balls that dropped still count +1 each)

    # --- Position term (only when the turn continues), scaled by the skill's position_weight
    # Each makeable next shot gets an ease in 0..1 = cos(cut) x (1 - travel / position_max_dist).
    # position = (1 - option_share) x best ease + option_share x min(#good options, option_cap) / option_cap
    position_max_dist: float = 3.0    # m, cue->ghost + target->pocket at which ease reaches 0
    option_min_ease: float = 0.3      # a next shot at least this easy counts as an "option"
    option_cap: int = 3               # more options than this earn nothing extra
    option_share: float = 0.25        # share of the position term that comes from # of options

    # --- Max node: candidate generation ----------------------------------------------------
    max_cut_deg: float = 75.0                         # drop target/pocket pairs cut thinner than this
    path_clearance: float = 2.0                       # in ball radii; other balls must be farther from each path
    # Pocket offsets ("cheating the pocket"): besides the pocket centre, send the target to a
    # spot on each side of it, this fraction of the way from the centre to the edge of the
    # usable opening (worked out per shot: about +-1.5 cm for corners, +-5 cm for sides).
    # Each spot still pots, but gives a slightly fuller/thinner hit, so the cue ball ends up
    # somewhere different. Replaces the plan's +-0.5 deg cue-angle offsets, which potted
    # only ~20% (see FLAGS.md). 0 turns the offsets off (centre only).
    pocket_offset_frac: float = 0.5
    # Power = (estimated minimum power to reach the pocket) x each multiplier, then clamped.
    power_multipliers: tuple[float, ...] = (1.2, 1.6, 2.2)
    min_power: float = 0.03
    max_power: float = 1.0

    # --- Search budget (two-stage sampling) ------------------------------------------------
    stage1_samples: int = 8           # noisy samples per candidate in the first pass
    stage2_keep: int = 10             # best candidates kept for the second pass
    stage2_samples: int = 100         # extra samples for each kept candidate. Raised from 40:
                                      # Beginner picks were stable across seeds on 15/24 tables
                                      # at 40 vs 19/24 at 120; avg ~2 s per recommendation.
    n_alternatives: int = 3           # alternatives returned, with distinct (target, pocket)

    def skill(self, name: str) -> SkillProfile:
        """Look up a skill profile, with a clear error for typos like 'beginner'."""
        try:
            return self.skills[name]
        except KeyError:
            raise ValueError(f"Unknown skill {name!r}; expected one of {list(self.skills)}") from None


DEFAULT = AgentConfig()


def noise_free(config: AgentConfig = DEFAULT) -> AgentConfig:
    """Same config with zero execution noise at every skill (the 'perfect player' baseline).
    Position weights are kept so the planner still differs by skill only through them."""
    skills = {k: replace(p, aim_sigma_deg=0.0, power_sigma=0.0) for k, p in config.skills.items()}
    return replace(config, skills=MappingProxyType(skills))
