"""Simpler agents to compare the expectimax agent against (experiments and slides).

All have recommend's signature: f(state, skill, seed=None, config=None) -> Recommendation,
so the experiment runner can swap them in.

  random_legal     picks a random candidate shot (any legal, makeable pot)
  greedy           picks the geometrically easiest pot (best cut angle x distance), centre of
                   the pocket, medium power. No simulation when choosing.
  noise_free       the same expectimax, but planning as if the player never misses (sigma = 0).
                   Shows what ignoring the player's skill costs.

How they choose differs, but they are all *measured* the same way as the real agent: their
chosen shot is played stage1_samples + stage2_samples times with the given skill's noise, and
expected_value / success_prob come from those samples. One difference: recommend() reports the
samples it also used to pick its winner, which flatters it slightly. For a fair comparison,
experiments should replay every agent's chosen shot with fresh noise (noise.sample_shot).
Baselines return no alternatives.
"""
from __future__ import annotations

import warnings
from dataclasses import replace

from agent.candidates import Candidate, generate
from agent.config import DEFAULT, AgentConfig, noise_free as noise_free_config
from agent.evaluate import shot_ease
from agent.noise import draw, make_rng
from agent.recommend import (Scored, _check, _play, _to_recommendation, hit_candidates,
                             recommend)
from agent.rules import legal_targets
from core.state import Recommendation, TableState

MEDIUM = 1.6      # the middle power multiplier, used by greedy


def _candidates(state: TableState, config: AgentConfig) -> list[Candidate]:
    _check(state)
    if not legal_targets(state):
        raise ValueError("No legal target balls on the table.")
    return generate(state, legal_targets(state), config) or hit_candidates(state, config)


def _measure(state: TableState, cand: Candidate, skill: str, rng, config: AgentConfig) -> Recommendation:
    """Play `cand` with the skill's noise, as many times as the real agent's finalists get."""
    s = Scored(cand)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        _play(state, [s], draw(config.stage1_samples + config.stage2_samples, rng),
              config.skill(skill), config)
        return _to_recommendation(state, s)


def random_legal(state: TableState, skill: str, seed=None,
                 config: AgentConfig | None = None) -> Recommendation:
    config = config or DEFAULT
    config.skill(skill)
    rng = make_rng(seed)
    cand = rng.choice(_candidates(state, config))
    return _measure(state, cand, skill, rng, config)


def greedy(state: TableState, skill: str, seed=None,
           config: AgentConfig | None = None) -> Recommendation:
    config = config or DEFAULT
    config.skill(skill)
    cands = _candidates(state, config)
    # Prefer centre-of-pocket, medium-power versions; fall back to whatever exists.
    plain = [c for c in cands if c.pocket_offset == 0 and c.power_mult == MEDIUM] or cands
    cand = max(plain, key=lambda c: shot_ease(c.cut_deg, c.pair.cue_dist + c.pair.object_dist, config))
    return _measure(state, cand, skill, make_rng(seed), config)


def noise_free(state: TableState, skill: str, seed=None,
               config: AgentConfig | None = None) -> Recommendation:
    config = config or DEFAULT
    config.skill(skill)
    # With sigma = 0 every sample is identical, so one per stage is enough to choose.
    planner = replace(noise_free_config(config), stage1_samples=1, stage2_samples=1)
    chosen = recommend(state, skill, seed=seed, config=planner)
    cand = next(c for c in _candidates(state, config) + hit_candidates(state, config)
                if c.shot == chosen.shot and (c.pair.target, c.pair.pocket) == (chosen.target, chosen.pocket))
    return _measure(state, cand, skill, make_rng(seed), config)


BASELINES = {"random": random_legal, "greedy": greedy, "noise_free": noise_free}
