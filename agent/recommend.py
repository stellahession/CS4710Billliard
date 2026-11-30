"""The agent: recommend(state, skill) -> Recommendation, by expectimax over noisy shots.

    MAX node     choose among the candidate shots (agent/candidates.py)
    CHANCE node  the player's execution error (agent/noise.py), estimated by sampling:
                 play the shot with N different "wobbles" through the physics simulator
    LEAF         score each simulated result (agent/evaluate.py)

    expected value(shot) = mean score over its samples;  pick the shot with the highest.

Two-stage sampling, so time goes to the shots that matter:
  1. every candidate gets stage1_samples tries (the same wobbles for all of them);
  2. the best stage2_keep candidates get stage2_samples more tries (again shared wobbles).
     Stage 2 first keeps the best version of each (target, pocket) pair, so the alternatives
     are measured as carefully as the winner; leftover slots go to the next-best versions.
Final ranking uses every sample a candidate got. Alternatives are the next best kept
candidates with a different (target, pocket).

seed=None gives a fresh random result each call; any int makes it reproducible.
"""
from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, field

from agent.candidates import Candidate, generate
from agent.config import DEFAULT, AgentConfig, SkillProfile
from agent.evaluate import evaluate
from agent.noise import Draw, apply, draw, make_rng
from agent.rules import legal_targets
from core.state import BALL_R, POCKETS, Recommendation, Shot, TableState
from physics.simulate import simulate

FALLBACK_POWER = 0.2      # "just hit it" power when no pot is makeable


@dataclass
class Scored:
    """A candidate and the scores of the samples played so far."""
    cand: Candidate
    scores: list[float] = field(default_factory=list)
    successes: int = 0

    @property
    def ev(self) -> float:
        return sum(self.scores) / len(self.scores)

    @property
    def success_prob(self) -> float:
        return self.successes / len(self.scores)


def recommend(state: TableState, skill: str, seed=None,
              config: AgentConfig | None = None) -> Recommendation:
    """Best shot for a player of `skill` ("Beginner" | "Intermediate" | "Advanced")."""
    config = config or DEFAULT
    profile = config.skill(skill)
    _check(state)
    rng = make_rng(seed)

    cands = generate(state, legal_targets(state), config) or _fallback_candidates(state)
    if not cands:
        raise ValueError("No legal target balls on the table.")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)    # an odd shot that doesn't settle
        # Stage 1: every candidate, shared wobbles.
        scored = [Scored(c) for c in cands]
        _play(state, scored, draw(config.stage1_samples, rng), profile, config)
        # Stage 2: the most promising, more shared wobbles.
        kept = _keep_for_stage2(scored, config.stage2_keep)
        _play(state, kept, draw(config.stage2_samples, rng), profile, config)

        kept.sort(key=lambda s: (s.ev, s.success_prob), reverse=True)
        best = kept[0]
        alts, seen = [], {best.cand.key}
        for s in kept[1:]:
            if len(alts) == config.n_alternatives:
                break
            if s.cand.key not in seen:
                seen.add(s.cand.key)
                alts.append(s)
        rec = _to_recommendation(state, best)
        rec.alternatives = [_to_recommendation(state, s) for s in alts]
    return rec


def ghost_point(state: TableState, rec: Recommendation) -> tuple[float, float] | None:
    """Where the cue ball's centre is when it first touches the target (for drawing).

    Follows the shot's aim line from the cue ball to the first point 2R from the target's
    centre. None if the aim line misses the target (only possible for a fallback shot).
    """
    cue = next(b for b in state.balls if b.id == 0)
    t = next(b for b in state.balls if b.id == rec.target)
    dx, dy = math.cos(rec.shot.angle), math.sin(rec.shot.angle)
    fx, fy = cue.x - t.x, cue.y - t.y
    b = fx * dx + fy * dy
    disc = b * b - (fx * fx + fy * fy - (2 * BALL_R) ** 2)
    if disc < 0:
        return None
    s = -b - math.sqrt(disc)
    return (cue.x + s * dx, cue.y + s * dy)


# --- helpers -----------------------------------------------------------------------

def _check(state: TableState) -> None:
    ids = [b.id for b in state.balls]
    if len(ids) != len(set(ids)):
        raise ValueError("Each ball id must appear once.")
    cue = next((b for b in state.balls if b.id == 0), None)
    if cue is None or cue.pocketed:
        raise ValueError("The cue ball (id 0) must be on the table.")


def _play(state: TableState, group: list[Scored], draws: list[Draw],
          profile: SkillProfile, config: AgentConfig) -> None:
    """Chance node: play every candidate in `group` once per draw and record the scores."""
    for s in group:
        c = s.cand
        for z in draws:
            result = simulate(state, apply(c.shot, z, profile))
            ev = evaluate(state, result, c.pair.target, c.pair.pocket, profile, config)
            s.scores.append(ev.score)
            s.successes += ev.success


def _keep_for_stage2(scored: list[Scored], n: int) -> list[Scored]:
    """Best version of each (target, pocket) pair first, then the next-best versions."""
    ranked = sorted(scored, key=lambda s: s.ev, reverse=True)
    kept, seen = [], set()
    for s in ranked:
        if s.cand.key not in seen:
            seen.add(s.cand.key)
            kept.append(s)
    kept = kept[:n]
    for s in ranked:
        if len(kept) >= n:
            break
        if s not in kept:
            kept.append(s)
    return kept


def _fallback_candidates(state: TableState) -> list[Candidate]:
    """No pot is makeable (everything blocked or too thin): just hit a legal ball full-on,
    so at least it isn't a foul. Called pocket = the target's nearest pocket."""
    from agent.candidates import Pair
    cue = next(b for b in state.balls if b.id == 0)
    out = []
    for tid in legal_targets(state):
        t = next(b for b in state.balls if b.id == tid)
        angle = math.atan2(t.y - cue.y, t.x - cue.x)
        k = min(range(len(POCKETS)), key=lambda i: math.hypot(t.x - POCKETS[i][0], t.y - POCKETS[i][1]))
        pair = Pair(target=tid, pocket=k, ghost=(t.x, t.y), aim_point=POCKETS[k], angle=angle,
                    cut_deg=0.0, cue_dist=math.hypot(t.x - cue.x, t.y - cue.y), object_dist=0.0,
                    base_power=FALLBACK_POWER)
        out.append(Candidate(pair=pair, shot=Shot(angle, FALLBACK_POWER), ghost=(t.x, t.y),
                             aim_point=POCKETS[k], cut_deg=0.0, pocket_offset=0.0, power_mult=1.0))
    return out


def _to_recommendation(state: TableState, s: Scored) -> Recommendation:
    c = s.cand
    preview = simulate(state, c.shot, record_paths=True)    # noise-free, for drawing
    return Recommendation(shot=c.shot, target=c.pair.target, pocket=c.pair.pocket,
                          expected_value=s.ev, success_prob=s.success_prob, preview=preview)
