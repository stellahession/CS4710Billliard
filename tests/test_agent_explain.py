import re
from dataclasses import replace
from pathlib import Path

import pytest

from agent.config import DEFAULT
from agent.explain import ball_name, chance_sentence, cut_of, explain, start_state
from agent.recommend import recommend
from app.tablegen import random_table
from core.state import TableState

FAST = replace(DEFAULT, stage1_samples=4, stage2_keep=5, stage2_samples=8)


@pytest.fixture(scope="module")
def table():
    state = random_table(7, 7, seed=1)
    state.group = "solids"
    return state


def test_ball_names_use_type_and_number_not_colour():
    assert ball_name(3) == "the solid 3"
    assert ball_name(11) == "the stripe 11"
    assert ball_name(8) == "the 8"


def test_beginner_text_says_where_the_target_is(table):
    rec = recommend(table, "Beginner", seed=1, config=FAST)
    assert re.search(r"the (solid|stripe) \d+ \((near|in) the ", explain(rec, "Beginner")) or rec.target == 8


def test_chance_sentence_uses_simple_fractions():
    assert "2 out of 3" in chance_sentence(0.65)
    assert "1 out of 2" in chance_sentence(0.5)
    assert "almost every time" in chance_sentence(0.97)


def test_beginner_text_has_no_jargon_or_numbers_beyond_the_chance(table):
    rec = recommend(table, "Beginner", seed=1, config=FAST)
    text = explain(rec, "Beginner")
    assert "°" not in text and "expected value" not in text.lower() and "cut" not in text.lower()
    assert "shaded circle" in text or "no good pot" in text


def test_advanced_text_has_the_numbers(table):
    rec = recommend(table, "Advanced", seed=1, config=FAST)
    text = explain(rec, "Advanced")
    assert f"{rec.success_prob:.0%}" in text and f"{rec.expected_value:+.2f}" in text
    assert re.search(r"\d+° cut", text)


def test_intermediate_and_advanced_explain_the_choice_beginner_does_not(table):
    for skill in ("Intermediate", "Advanced"):
        rec = recommend(table, skill, seed=1, config=FAST)
        if rec.alternatives:
            assert "Chosen over" in explain(rec, skill)
    assert "Chosen over" not in explain(recommend(table, "Beginner", seed=1, config=FAST), "Beginner")


def test_start_state_recovers_the_input_table(table):
    rec = recommend(table, "Advanced", seed=1, config=FAST)
    before = {b.id: (round(b.x, 6), round(b.y, 6)) for b in start_state(rec).balls}
    assert before == {b.id: (round(b.x, 6), round(b.y, 6)) for b in table.balls}


def test_cut_of_matches_a_straight_shot():
    state = TableState.from_json((Path(__file__).parent / "fixtures" / "straight_shot.json").read_text())
    rec = recommend(state, "Advanced", seed=0, config=FAST)
    assert 0 <= cut_of(rec) < 75


def test_unknown_skill_is_an_error(table):
    rec = recommend(table, "Advanced", seed=1, config=FAST)
    with pytest.raises(ValueError):
        explain(rec, "Pro")
