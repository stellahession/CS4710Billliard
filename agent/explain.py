"""explain(rec, skill) -> str: the recommendation in words, with detail matched to the player.

    Beginner      plain words: which ball (type, number, where it is), which pocket, aim at
                the shaded circle, how hard,
                  and the chance as "about 2 out of 3 times". No angles, no jargon.
    Intermediate  adds how thin the cut is, where the cue ball should end up and what that
                  leaves, and why this shot beat the best alternative.
    Advanced      the numbers: cut angle, power, success %, expected value, the leave and next
                  shot, and the comparison with the best alternative.

Fill-in-the-blank templates, so the text is instant, always matches the numbers, and is easy
to test. Everything is worked out from the Recommendation itself: the noise-free preview
holds where every ball started and where it stopped, so no extra arguments are needed.
"""
from __future__ import annotations

import math
from dataclasses import replace

from agent.candidates import dist_to_segment, makeable_pairs
from agent.config import DEFAULT
from agent.evaluate import shot_ease
from agent.rules import judge, legal_targets
from core.state import POCKETS, TABLE_H, TABLE_W, Ball, Recommendation, TableState
from physics import params

POCKET_NAMES = ["bottom-left corner", "bottom side pocket", "bottom-right corner",
                "top-left corner", "top side pocket", "top-right corner"]
SHORT_POCKET_NAMES = ["bottom-left", "bottom-middle", "bottom-right",
                      "top-left", "top-middle", "top-right"]
FRACTIONS = [(1, 10), (1, 5), (1, 4), (1, 3), (1, 2), (2, 3), (3, 4), (4, 5), (9, 10)]


# --- small wording helpers ---------------------------------------------------------

def ball_name(bid: int) -> str:
    """'the solid 3', 'the stripe 11', 'the 8'.

    No colours: vision only knows a ball's type, and numbers the balls within each group in
    scan order, so a ball the app labels 3 can be any solid on the real table. The number
    matches the label in the app's picture.
    """
    if bid == 8:
        return "the 8"
    return f"the {'solid' if bid < 8 else 'stripe'} {bid}"


def ball_with_place(rec: Recommendation, bid: int) -> str:
    """'the solid 3 (near the top-left corner)': type and number plus where it sits."""
    ball = next((b for b in start_state(rec).balls if b.id == bid), None)
    return ball_name(bid) + (f" ({place_word(ball.x, ball.y)})" if ball else "")


def speed_word(power: float) -> str:
    """'soft' | 'medium' | 'firm' | 'hard'."""
    if power < 0.12:
        return "soft"
    if power < 0.25:
        return "medium"
    if power < 0.45:
        return "firm"
    return "hard"


def hit_phrase(power: float) -> str:
    """How to hit it, for beginners: 'softly', 'at medium speed', 'firmly', 'hard'."""
    return {"soft": "softly", "medium": "at medium speed", "firm": "firmly", "hard": "hard"}[speed_word(power)]


def cut_word(cut_deg: float) -> str:
    if cut_deg < 10:
        return "nearly straight"
    if cut_deg < 30:
        return "gentle cut"
    if cut_deg < 50:
        return "medium cut"
    return "thin cut"


def chance_sentence(p: float) -> str:
    """'Good chance: you'll make this about 2 out of 3 times.'"""
    if p >= 0.95:
        return "Very likely: you'll make this almost every time."
    if p < 0.05:
        return "This one is a long shot, but it's the best option on this table."
    a, b = min(FRACTIONS, key=lambda f: abs(f[0] / f[1] - p))
    lead = ("Very likely" if p >= 0.8 else "Good chance" if p >= 0.6 else
            "Fair chance" if p >= 0.35 else "Tough shot")
    return f"{lead}: you'll make this about {a} out of {b} times."


def place_word(x: float, y: float) -> str:
    """A spot on the table: 'in the middle of the table', 'near the top-left corner'.

    Directions follow the app's picture (long side horizontal). Portrait phone screenshots
    show the table rotated, so 'top-right' here is a different corner on the phone."""
    col = "left" if x < TABLE_W / 3 else "right" if x > 2 * TABLE_W / 3 else "middle"
    row = "bottom" if y < TABLE_H / 3 else "top" if y > 2 * TABLE_H / 3 else "middle"
    if row == col == "middle":
        return "in the middle of the table"
    if col == "middle":
        return f"near the {row} rail"
    if row == "middle":
        return f"near the {col} end"
    return f"near the {row}-{col} corner"


def ease_word(ease: float) -> str:
    return "an easy" if ease >= 0.5 else "a makeable" if ease >= 0.25 else "a hard"


# --- facts recovered from the recommendation ---------------------------------------

def start_state(rec: Recommendation) -> TableState:
    """The table before the shot: final positions, with moved balls put back where they started."""
    final, paths = rec.preview.final, rec.preview.paths or {}
    shot_potted = set(rec.preview.pocketed)
    balls = []
    for b in final.balls:
        if b.id in paths:
            x, y = paths[b.id][0]
            balls.append(Ball(b.id, x, y, False))
        else:
            balls.append(Ball(b.id, b.x, b.y, b.pocketed and b.id not in shot_potted))
    return TableState(balls, final.group)


def cut_of(rec: Recommendation) -> float | None:
    """Cut angle in degrees: between the cue's aim and the target's direction after contact."""
    path = (rec.preview.paths or {}).get(rec.target)
    if not path or len(path) < 2:
        return None
    tx, ty = path[1][0] - path[0][0], path[1][1] - path[0][1]
    diff = abs(math.atan2(ty, tx) - rec.shot.angle) % (2 * math.pi)
    return math.degrees(min(diff, 2 * math.pi - diff))


def is_pot(rec: Recommendation) -> bool:
    """True if the shot sends the target at its named pocket; False for a "just hit it" shot."""
    path = (rec.preview.paths or {}).get(rec.target)
    if not path or len(path) < 2:
        return False
    (x0, y0), (x1, y1) = path[:2]
    px, py = POCKETS[rec.pocket]
    scale = math.hypot(px - x0, py - y0) / math.hypot(x1 - x0, y1 - y0)
    end = (x0 + (x1 - x0) * scale, y0 + (y1 - y0) * scale)      # carried on as far as the pocket
    return dist_to_segment((px, py), (x0, y0), end) <= params.POCKET_R


def _plain_hit(rec: Recommendation) -> str:
    """Text for a "just hit it" shot. A very low expected value means it usually fouls."""
    how = f"hit {ball_with_place(rec, rec.target)} {hit_phrase(rec.shot.power)}, along the line in the picture"
    if rec.expected_value < DEFAULT.w_foul / 2:
        return f"There's no good pot on this table, and a foul is likely.\nYour best try: {how}."
    return f"There's no good pot on this table.\nJust {how}, to avoid a foul."


def leave_of(rec: Recommendation):
    """(cue x, cue y, best next pair, its ease) if the noise-free shot keeps the turn, else None."""
    before = start_state(rec)
    out = judge(before, rec.preview, rec.target, rec.pocket)
    if not out.turn_continues:
        return None
    after = replace(rec.preview.final, group=out.group_after)
    cue = next(b for b in after.balls if b.id == 0)
    pairs = makeable_pairs(after, legal_targets(after))
    if not pairs:
        return (cue.x, cue.y, None, 0.0)
    best = max(pairs, key=lambda p: shot_ease(p.cut_deg, p.cue_dist + p.object_dist))
    return (cue.x, cue.y, best, shot_ease(best.cut_deg, best.cue_dist + best.object_dist))


def _leave_ease(rec: Recommendation) -> float:
    leave = leave_of(rec)
    return leave[3] if leave else 0.0


# --- the three levels --------------------------------------------------------------

def explain(rec: Recommendation, skill: str) -> str:
    """Plain-text explanation of `rec` for a player of `skill`; lines separated by newlines."""
    if skill == "Beginner":
        return _beginner(rec)
    if skill == "Intermediate":
        return _intermediate(rec)
    if skill == "Advanced":
        return _advanced(rec)
    raise ValueError(f"Unknown skill {skill!r}")


def _beginner(rec: Recommendation) -> str:
    if not is_pot(rec):
        return _plain_hit(rec)
    target = ball_with_place(rec, rec.target)
    return (f"Hit {target} into the {POCKET_NAMES[rec.pocket]}.\n"
            f"Aim the cue ball at the shaded circle and hit it {hit_phrase(rec.shot.power)}.\n"
            f"{chance_sentence(rec.success_prob)}")


def _intermediate(rec: Recommendation) -> str:
    if not is_pot(rec):
        return "\n".join([_plain_hit(rec)] + _why_not(rec, numbers=False))
    cut = cut_of(rec)
    cut_text = f" ({cut_word(cut)})" if cut is not None else ""
    verb = "Shoot" if cut is not None and cut < 10 else "Cut"
    lines = [f"{verb} {ball_with_place(rec, rec.target)} into the {POCKET_NAMES[rec.pocket]}{cut_text}, "
             f"{speed_word(rec.shot.power)} speed.",
             f"Makes it about {rec.success_prob:.0%} of the time."]
    leave = leave_of(rec)
    if leave:
        x, y, pair, ease = leave
        if pair:
            lines.append(f"The cue ball should stop {place_word(x, y)}, leaving {ease_word(ease)} "
                         f"shot on {ball_name(pair.target)}.")
        else:
            lines.append(f"The cue ball should stop {place_word(x, y)}, but there's no clear next shot.")
    lines += _why_not(rec, numbers=False)
    return "\n".join(lines)


def _advanced(rec: Recommendation) -> str:
    if not is_pot(rec):
        return "\n".join([_plain_hit(rec), f"Power {rec.shot.power:.2f}, success {rec.success_prob:.0%}, "
                          f"expected value {rec.expected_value:+.2f}."] + _why_not(rec, numbers=True))
    cut = cut_of(rec)
    cut_text = f"{cut:.0f}° cut, " if cut is not None else ""
    lines = [f"{rec.target} → {SHORT_POCKET_NAMES[rec.pocket]}: {cut_text}power {rec.shot.power:.2f}.",
             f"Success {rec.success_prob:.0%}, expected value {rec.expected_value:+.2f}."]
    leave = leave_of(rec)
    if leave:
        x, y, pair, ease = leave
        nxt = (f"next shot {pair.target} → {SHORT_POCKET_NAMES[pair.pocket]}, {pair.cut_deg:.0f}° cut"
               if pair else "no clear next shot")
        lines.append(f"Leave: cue ball near ({x:.1f}, {y:.1f}); {nxt}.")
    lines += _why_not(rec, numbers=True)
    return "\n".join(lines)


def _why_not(rec: Recommendation, numbers: bool) -> list[str]:
    """One line on why this shot beat the best alternative, from success % and the leave.

    The agent ranks by expected value, which also counts fouls and position. So the reason is
    whichever of those differs: pot rate, the next shot's ease, or (if neither) foul risk.
    """
    if not rec.alternatives or not is_pot(rec.alternatives[0]):
        return []
    alt = rec.alternatives[0]
    pot_diff = alt.success_prob - rec.success_prob          # > 0: the alternative pots more
    better_leave = _leave_ease(rec) - _leave_ease(alt) > 0.05
    if pot_diff > 0.02:
        size = "slightly " if pot_diff < 0.1 else ""
        if numbers:
            reason = f"{size}lower pot rate but " + ("better position" if better_leave else "less foul risk")
        else:
            more = "a bit more often" if pot_diff < 0.1 else "more often"
            reason = f"that one goes in {more}, but " + (
                "leaves a harder next shot" if better_leave else "is more likely to foul or scratch")
    elif pot_diff < -0.02:
        if numbers:
            reason = "higher pot rate" + (" and better position" if better_leave else "")
        else:
            reason = "this one is more likely to go in" + (
                " and leaves a better next shot" if better_leave else "")
    else:
        if numbers:
            reason = "similar pot rate, " + ("better position" if better_leave else "less foul risk")
        else:
            reason = "both go in about as often, but this one " + (
                "leaves a better next shot" if better_leave else "is less likely to foul")
    if numbers:
        return [f"Chosen over {alt.target} → {SHORT_POCKET_NAMES[alt.pocket]} "
                f"({alt.success_prob:.0%}, {alt.expected_value:+.2f}): {reason}."]
    return [f"Chosen over {ball_name(alt.target)} into the {POCKET_NAMES[alt.pocket]}: {reason}."]
