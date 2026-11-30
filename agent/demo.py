"""Command-line demo of the agent: run it on a table without the app.

    python -m agent.demo tests/fixtures/simple_cut.json
    python -m agent.demo --random 3 --group solids --skill Advanced --save shot.png
    python -m agent.demo tests/fixtures/simple_cut.json --baselines

For each skill level (all three by default) it prints the recommended shot, success chance,
expected value, time taken, the alternatives and the explanation text. --baselines adds the
random / greedy / noise-free agents for comparison. --save draws the table with the
recommended shot (ghost ball, aim line, predicted paths) for the first skill listed.

Drawing reuses the table and ball styles from Todd's physics viewer (physics/demo.py).
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

from agent.baselines import BASELINES
from agent.config import SKILL_NAMES
from agent.explain import SHORT_POCKET_NAMES, explain
from agent.recommend import ghost_point, recommend
from core.state import BALL_R, Recommendation, TableState


def load_table(args) -> tuple[TableState, str]:
    if args.random is not None:
        from app.tablegen import random_table
        state = random_table(seed=args.random)
        name = f"random table (seed {args.random})"
    elif args.fixture:
        state = TableState.from_json(args.fixture.read_text())
        name = args.fixture.stem
    else:
        raise SystemExit("Give a fixture path or --random SEED.")
    if args.group:
        state.group = args.group
    return state, name


def shot_line(rec: Recommendation) -> str:
    return (f"ball {rec.target:>2} -> {SHORT_POCKET_NAMES[rec.pocket]:<13} "
            f"success {rec.success_prob:4.0%}   EV {rec.expected_value:+.2f}   "
            f"power {rec.shot.power:.2f}")


def save_picture(state: TableState, rec: Recommendation, skill: str, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle
    from physics.demo import COLOURS, ball_style, draw_table

    fig, ax = plt.subplots(figsize=(10, 5.6))
    draw_table(ax)
    for alt in rec.alternatives:                     # alternatives: target ball's path, faint
        pts = (alt.preview.paths or {}).get(alt.target)
        if pts:
            xs, ys = zip(*pts)
            ax.plot(xs, ys, color="white", alpha=0.35, linewidth=1, linestyle=":")
    for bid, pts in (rec.preview.paths or {}).items():
        xs, ys = zip(*pts)
        colour = {0: "white", 8: "black"}.get(bid) or COLOURS[bid if bid < 8 else bid - 8]
        ax.plot(xs, ys, color=colour, alpha=0.8, linewidth=1.5, linestyle="--")
    for b in state.balls:
        if b.pocketed:
            continue
        ax.add_patch(Circle((b.x, b.y), BALL_R, zorder=3, **ball_style(b.id)))
        if b.id:
            ax.text(b.x, b.y, str(b.id), ha="center", va="center", fontsize=6, zorder=4,
                    color="white" if b.id == 8 else "black")
    ghost = ghost_point(state, rec)
    if ghost:
        cue = next(b for b in state.balls if b.id == 0)
        ax.plot([cue.x, ghost[0]], [cue.y, ghost[1]], color="yellow", linewidth=1.5, zorder=2)
        ax.add_patch(Circle(ghost, BALL_R, facecolor="white", alpha=0.35, edgecolor="yellow",
                            linestyle="--", zorder=3))
    ax.set_title(f"{skill}: ball {rec.target} -> {SHORT_POCKET_NAMES[rec.pocket]}, "
                 f"success {rec.success_prob:.0%}, EV {rec.expected_value:+.2f}")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m agent.demo", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("fixture", type=Path, nargs="?", help="table JSON, e.g. tests/fixtures/simple_cut.json")
    parser.add_argument("--random", type=int, metavar="SEED", help="use app.tablegen.random_table(seed=SEED)")
    parser.add_argument("--group", choices=["open", "solids", "stripes"], help="override the table's group")
    parser.add_argument("--skill", choices=SKILL_NAMES, action="append",
                        help="skill level (repeatable; default: all three)")
    parser.add_argument("--seed", type=int, default=0, help="random seed for the search (default 0)")
    parser.add_argument("--baselines", action="store_true", help="also run the baseline agents")
    parser.add_argument("--save", type=Path, help="save a .png of the first skill's recommendation")
    args = parser.parse_args(argv)

    state, name = load_table(args)
    skills = args.skill or list(SKILL_NAMES)
    live = sum(not b.pocketed for b in state.balls) - 1
    print(f"Table: {name}   group: {state.group}   object balls on table: {live}\n")

    first = None
    for skill in skills:
        start = time.perf_counter()
        rec = recommend(state, skill, seed=args.seed)
        took = time.perf_counter() - start
        first = first or (skill, rec)
        print(f"=== {skill}  ({took:.1f} s)")
        print("  best:  " + shot_line(rec))
        for i, alt in enumerate(rec.alternatives, 1):
            print(f"  alt {i}: " + shot_line(alt))
        print("  " + explain(rec, skill).replace("\n", "\n  "))
        if args.baselines:
            for bname, agent in BASELINES.items():
                b = agent(state, skill, seed=args.seed)
                print(f"  [{bname:>10}] " + shot_line(b))
        print()

    if args.save:
        save_picture(state, first[1], first[0], args.save)
        print(f"Saved {args.save}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
