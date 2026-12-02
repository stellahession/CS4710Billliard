"""Max node: list the shots worth considering.

Two layers, so the evaluation's position term can reuse the cheap geometry without
building shots:

  makeable_pairs(state, targets)  every (target ball, pocket) pair that passes the geometry
                                  checks: ghost ball on the table, cue path clear, object-ball
                                  path clear, cut angle below max_cut_deg. No simulation.
  generate(state, targets)        each pair x pocket offsets x power multipliers -> Candidate shots.

Ghost ball: to send the target towards the pocket, the cue ball must touch it from the
opposite side, so its centre goes to   ghost = target - 2R * (unit vector target -> pocket).
Cut angle: the angle between the cue's path (cue -> ghost) and the target's path
(target -> pocket). 0 deg is a straight-in shot; near 90 deg the target barely moves.

Pocket offsets ("cheating the pocket"): besides the pocket centre, the target is also sent
to a spot on each side of it, part-way to the edge of the usable opening. Each spot gets its own ghost ball, so the hit is
slightly fuller or thinner; the target still drops but the cue ball leaves on a different
line. The player never aims at the pocket: they aim the cue ball at the ghost ball.

`targets` is a list of ball ids the shooter may hit first (rules.py decides that).
Physics constants are read as params.NAME at call time so Todd's retuning flows through.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from agent.config import DEFAULT, AgentConfig
from core.state import BALL_R, POCKETS, TABLE_H, TABLE_W, Ball, Shot, TableState
from physics import params

Point = tuple[float, float]


@dataclass(frozen=True)
class Pair:
    """A geometrically makeable (target, pocket) pair with its ideal aim."""
    target: int
    pocket: int               # index into POCKETS
    ghost: Point              # where the cue ball's centre must be at contact
    aim_point: Point          # where the target ball's centre is sent (inside the pocket mouth)
    angle: float              # radians, cue -> ghost (the noise-free aim)
    cut_deg: float
    cue_dist: float           # m, cue centre -> ghost
    object_dist: float        # m, target centre -> aim point
    base_power: float         # estimated minimum power that just gets the target to the pocket


@dataclass(frozen=True)
class Candidate:
    """One concrete shot to evaluate: a pair plus a pocket offset and a power choice."""
    pair: Pair
    shot: Shot
    ghost: Point              # ghost ball for this pocket spot (what the app draws)
    aim_point: Point          # the spot in the pocket the target is sent to
    cut_deg: float
    pocket_offset: float      # m, sideways from the pocket centre (0 = centre)
    power_mult: float

    @property
    def key(self) -> tuple[int, int]:
        """(target, pocket); alternatives must differ in this."""
        return (self.pair.target, self.pair.pocket)


# --- geometry helpers (small and pure, so they are easy to test and explain) ----------

def pocket_aim_point(pocket: int) -> Point:
    """The pocket's coordinates moved just inside the cushions, where a ball centre can go.

    Physics pockets a ball whose centre gets within POCKET_R of the pocket point. A centre
    can't get closer to a rail than BALL_R, so aiming at (BALL_R, BALL_R) for a corner or
    (W/2, BALL_R) for a side pocket keeps the target's path off the cushions.
    """
    px, py = POCKETS[pocket]
    return (min(max(px, BALL_R), TABLE_W - BALL_R), min(max(py, BALL_R), TABLE_H - BALL_R))


def ghost_ball(target: Point, aim_point: Point) -> Point | None:
    """Cue-ball centre at contact that sends `target` straight at `aim_point`."""
    dx, dy = aim_point[0] - target[0], aim_point[1] - target[1]
    d = math.hypot(dx, dy)
    if d < 1e-9:
        return None
    return (target[0] - 2 * BALL_R * dx / d, target[1] - 2 * BALL_R * dy / d)


def cut_angle_deg(cue: Point, ghost: Point, target: Point, aim_point: Point) -> float:
    """Angle between the cue's path (cue -> ghost) and the target's path (target -> aim)."""
    a = math.atan2(ghost[1] - cue[1], ghost[0] - cue[0])
    b = math.atan2(aim_point[1] - target[1], aim_point[0] - target[0])
    diff = abs(a - b) % (2 * math.pi)
    return math.degrees(min(diff, 2 * math.pi - diff))


def dist_to_segment(p: Point, a: Point, b: Point) -> float:
    """Shortest distance from point p to the segment a-b."""
    ax, ay = a
    dx, dy = b[0] - ax, b[1] - ay
    seg2 = dx * dx + dy * dy
    t = 0.0 if seg2 == 0 else max(0.0, min(1.0, ((p[0] - ax) * dx + (p[1] - ay) * dy) / seg2))
    return math.hypot(p[0] - (ax + t * dx), p[1] - (ay + t * dy))


def path_clear(a: Point, b: Point, others: list[Ball], clearance: float) -> bool:
    """True if no ball in `others` has its centre within `clearance` of the segment a-b."""
    return all(dist_to_segment((o.x, o.y), a, b) >= clearance for o in others)


def crosses_other_pocket(target: Point, aim_point: Point, pocket: int) -> bool:
    """True if a ball rolling from `target` to `aim_point` would drop in another pocket first."""
    return any(k != pocket
               and dist_to_segment(p, target, aim_point) <= params.POCKET_R
               # heading towards it (physics lets a ball roll out of a pocket mouth)
               and (p[0] - target[0]) * (aim_point[0] - target[0])
               + (p[1] - target[1]) * (aim_point[1] - target[1]) > 0
               for k, p in enumerate(POCKETS))


def on_table(p: Point) -> bool:
    return BALL_R <= p[0] <= TABLE_W - BALL_R and BALL_R <= p[1] <= TABLE_H - BALL_R


def estimate_power(cue_dist: float, object_dist: float, cut_deg: float) -> float:
    """Minimum power (0-1) that gets the target ball to the pocket, ignoring noise.

    No spin, constant deceleration a = DECEL, so a ball at speed v rolls v^2 / (2a).
      - The cue ball must still be moving at v1 after rolling cue_dist:   v0^2 = v1^2 + 2a*cue_dist
      - An equal-mass hit at cut angle t gives the target u = v1 * cos(t) * (1 + E_BALL) / 2
      - The target must roll object_dist:                                 u^2 >= 2a*object_dist
    Power is linear in speed in physics.simulate: v0 = power * V_MAX.
    """
    a = params.DECEL
    transfer = math.cos(math.radians(cut_deg)) * (1 + params.E_BALL) / 2
    v1_sq = 2 * a * object_dist / (transfer * transfer)
    v0 = math.sqrt(v1_sq + 2 * a * cue_dist)
    return v0 / params.V_MAX


# --- the two public functions ------------------------------------------------------

def makeable_pairs(state: TableState, targets, config: AgentConfig = DEFAULT) -> list[Pair]:
    """Every (target, pocket) pair whose ideal shot passes the geometry checks."""
    live = {b.id: b for b in state.balls if not b.pocketed}
    cue = live.get(0)
    if cue is None:
        return []
    clearance = config.path_clearance * BALL_R
    cue_xy = (cue.x, cue.y)
    pairs = []
    for tid in targets:
        t = live.get(tid)
        if t is None or tid == 0:
            continue
        t_xy = (t.x, t.y)
        # Balls that could block: everything except the cue and this target.
        others = [b for b in live.values() if b.id not in (0, tid)]
        for k in range(len(POCKETS)):
            aim = pocket_aim_point(k)
            ghost = ghost_ball(t_xy, aim)
            if ghost is None or not on_table(ghost):
                continue
            cue_dist = math.hypot(ghost[0] - cue.x, ghost[1] - cue.y)
            if cue_dist < 1e-6:
                continue
            cut = cut_angle_deg(cue_xy, ghost, t_xy, aim)
            if cut >= config.max_cut_deg:
                continue
            if not path_clear(cue_xy, ghost, others, clearance):
                continue
            if not path_clear(t_xy, aim, others, clearance):
                continue
            if crosses_other_pocket(t_xy, aim, k):
                continue
            object_dist = math.hypot(aim[0] - t.x, aim[1] - t.y)
            pairs.append(Pair(
                target=tid, pocket=k, ghost=ghost, aim_point=aim,
                angle=math.atan2(ghost[1] - cue.y, ghost[0] - cue.x),
                cut_deg=cut, cue_dist=cue_dist, object_dist=object_dist,
                base_power=estimate_power(cue_dist, object_dist, cut),
            ))
    return pairs


def pocket_spot(target: Point, centre: Point, offset: float) -> Point:
    """The point `offset` metres to the side of `centre`, across the target's path to it."""
    dx, dy = centre[0] - target[0], centre[1] - target[1]
    d = math.hypot(dx, dy)
    return (centre[0] - dy / d * offset, centre[1] + dx / d * offset)


def drops_on_the_way(target: Point, spot: Point, pocket: int) -> bool:
    """True if a ball rolling from `target` towards `spot` enters the pocket while still on
    the table, i.e. physics would capture it before it touches a cushion.

    The spot itself may sit beyond the rail (a corner's aim point is already against both
    rails, so any sideways shift crosses one). What matters is where the path first comes
    within POCKET_R of the pocket point: that entry point must be on the table.
    """
    px, py = POCKETS[pocket]
    r = params.POCKET_R
    dx, dy = spot[0] - target[0], spot[1] - target[1]
    fx, fy = target[0] - px, target[1] - py
    # Solve |target + s*(dx,dy) - pocket| = r for the first s (line-circle intersection).
    a, b, c = dx * dx + dy * dy, 2 * (fx * dx + fy * dy), fx * fx + fy * fy - r * r
    disc = b * b - 4 * a * c
    if a == 0 or disc < 0:
        return False
    s = (-b - math.sqrt(disc)) / (2 * a)
    if not 0 <= s <= 1:
        return False
    return on_table((target[0] + s * dx, target[1] + s * dy))


OPENING_STEP = 0.001       # m, resolution when measuring the usable pocket opening
MIN_OFFSET = 0.003         # m, an offset smaller than this isn't worth a separate shot


def opening_edges(target: Point, centre: Point, pocket: int) -> tuple[float, float]:
    """How far (m) the target's aim can move to each side of `centre` and still drop:
    (negative side, positive side). Measured by stepping outwards 1 mm at a time."""
    edges = []
    for sign in (-1, 1):
        off = 0.0
        while off < 2 * params.POCKET_R and drops_on_the_way(
                target, pocket_spot(target, centre, sign * (off + OPENING_STEP)), pocket):
            off += OPENING_STEP
        edges.append(sign * off)
    return edges[0], edges[1]


def pocket_offsets(target: Point, centre: Point, pocket: int, config: AgentConfig) -> list[float]:
    """Offsets to try: 0 (centre), plus one each side, `pocket_offset_frac` of the way to
    that side's edge of the opening. A side with no real room is left out."""
    offsets = [0.0]
    if config.pocket_offset_frac > 0:
        for edge in opening_edges(target, centre, pocket):
            off = edge * config.pocket_offset_frac
            if abs(off) >= MIN_OFFSET:
                offsets.append(off)
    return offsets


def generate(state: TableState, targets, config: AgentConfig = DEFAULT) -> list[Candidate]:
    """All candidate shots: each makeable pair x pocket offsets x power multipliers.

    An offset spot is dropped if it pushes the cut past max_cut_deg. Path checks are reused
    from the pair: a shift of a centimetre or two at the pocket moves the paths by millimetres.
    """
    cue = next((b for b in state.balls if b.id == 0 and not b.pocketed), None)
    balls = {b.id: b for b in state.balls}
    out = []
    for pair in makeable_pairs(state, targets, config):
        t_xy = (balls[pair.target].x, balls[pair.target].y)
        for off in pocket_offsets(t_xy, pair.aim_point, pair.pocket, config):
            if off == 0:
                aim, ghost, angle, cut, base = (pair.aim_point, pair.ghost, pair.angle,
                                                pair.cut_deg, pair.base_power)
            else:
                aim = pocket_spot(t_xy, pair.aim_point, off)
                ghost = ghost_ball(t_xy, aim)
                if ghost is None or not on_table(ghost):
                    continue
                cut = cut_angle_deg((cue.x, cue.y), ghost, t_xy, aim)
                if cut >= config.max_cut_deg:
                    continue
                angle = math.atan2(ghost[1] - cue.y, ghost[0] - cue.x)
                base = estimate_power(math.hypot(ghost[0] - cue.x, ghost[1] - cue.y),
                                      math.hypot(aim[0] - t_xy[0], aim[1] - t_xy[1]), cut)
            for mult in config.power_multipliers:
                power = min(max(base * mult, config.min_power), config.max_power)
                out.append(Candidate(pair=pair, shot=Shot(angle=angle, power=power), ghost=ghost,
                                     aim_point=aim, cut_deg=cut, pocket_offset=off,
                                     power_mult=mult))
    return out
