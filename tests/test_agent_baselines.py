from dataclasses import replace
from pathlib import Path

import pytest

from agent.baselines import BASELINES, greedy
from agent.config import DEFAULT
from agent.rules import legal_targets
from core.state import Ball, TableState

FAST = replace(DEFAULT, stage1_samples=4, stage2_keep=5, stage2_samples=8)
STATE = TableState.from_json((Path(__file__).parent / "fixtures" / "simple_cut.json").read_text())


@pytest.mark.parametrize("name", sorted(BASELINES))
def test_baselines_share_recommends_signature_and_pick_legal_shots(name):
    rec = BASELINES[name](STATE, "Intermediate", seed=0, config=FAST)
    assert rec.target in legal_targets(STATE)
    assert 0 <= rec.success_prob <= 1 and rec.alternatives == []
    again = BASELINES[name](STATE, "Intermediate", seed=0, config=FAST)
    assert (again.shot, again.expected_value) == (rec.shot, rec.expected_value)


def test_greedy_prefers_the_short_straight_shot():
    # Ball 3 is short and nearly straight into the bottom-right corner; ball 4 is far away.
    state = TableState([Ball(0, 2.1, 0.45), Ball(3, 2.3, 0.25), Ball(4, 0.5, 1.0)], "solids")
    assert greedy(state, "Beginner", seed=0, config=FAST).target == 3
