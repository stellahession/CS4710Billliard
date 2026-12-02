"""Leaf evaluation: turn one simulated shot into a score.

    win (legal 8)            -> w_win                     (game over, nothing else counts)
    loss (bad 8)             -> w_loss                    (game over, nothing else counts)
    otherwise                -> w_own_ball x own balls potted
                              + w_opponent_ball x opponent balls potted
                              + w_foul                      if it was a foul
                              + position_weight x position  if the turn continues

Position (0..1) is how good the cue ball's resting spot is for the next shot: mostly how easy
the easiest makeable next shot is, plus a little for having several decent options. It reuses
the candidate geometry (no simulation), so it's cheap enough to run on every sample.

A sample is a "success" if the target dropped in the named pocket without a foul (and, for
the 8, the game was won). recommend() reports the share of successes as the shot's success chance.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace

from agent.candidates import makeable_pairs
from agent.config import DEFAULT, AgentConfig, SkillProfile
from agent.rules import Outcome, judge, legal_targets, pocket_of
from core.state import ShotResult, TableState


@dataclass(frozen=True)
class Evaluation:
    score: float
    success: bool
    position: float               # 0..1, 0 if the turn didn't continue
    outcome: Outcome


def shot_ease(cut_deg: float, travel: float, config: AgentConfig = DEFAULT) -> float:
    """0..1: 1 is a short straight-in shot, 0 is a thin cut or a very long shot."""
    return max(0.0, math.cos(math.radians(cut_deg))) * max(0.0, 1 - travel / config.position_max_dist)


def position_score(state: TableState, config: AgentConfig = DEFAULT) -> float:
    """0..1: how good the cue ball's spot is for the shooter's next shot in `state`."""
    pairs = makeable_pairs(state, legal_targets(state), config)
    if not pairs:
        return 0.0
    eases = [shot_ease(p.cut_deg, p.cue_dist + p.object_dist, config) for p in pairs]
    best = max(eases)
    options = min(sum(e >= config.option_min_ease for e in eases), config.option_cap)
    return (1 - config.option_share) * best + config.option_share * options / config.option_cap


def evaluate(before: TableState, result: ShotResult, target: int, pocket: int,
             skill: SkillProfile, config: AgentConfig = DEFAULT) -> Evaluation:
    """Score one simulated shot aimed at `target` into `pocket`, for a player of `skill`."""
    out = judge(before, result, target, pocket)
    if out.win:
        return Evaluation(config.w_win, True, 0.0, out)
    if out.loss:
        return Evaluation(config.w_loss, False, 0.0, out)

    score = config.w_own_ball * out.own_potted + config.w_opponent_ball * out.opponent_potted
    if out.foul:
        score += config.w_foul
    position = 0.0
    if out.turn_continues:
        position = position_score(replace(result.final, group=out.group_after), config)
        score += skill.position_weight * position
    success = pocket_of(result, target) == pocket and not out.foul
    return Evaluation(score, success, position, out)
