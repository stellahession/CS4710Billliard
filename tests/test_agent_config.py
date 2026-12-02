import dataclasses

import pytest

from agent.config import DEFAULT, SKILL_NAMES, noise_free


def test_every_app_skill_has_a_profile():
    assert set(DEFAULT.skills) == set(SKILL_NAMES)


def test_noise_shrinks_and_position_weight_grows_with_skill():
    b, i, a = (DEFAULT.skill(n) for n in SKILL_NAMES)
    assert b.aim_sigma_deg > i.aim_sigma_deg > a.aim_sigma_deg > 0
    assert b.power_sigma > i.power_sigma > a.power_sigma > 0
    assert b.position_weight < i.position_weight < a.position_weight


def test_unknown_skill_is_a_clear_error():
    with pytest.raises(ValueError, match="Unknown skill"):
        DEFAULT.skill("beginner")


def test_config_is_frozen_and_default_is_not_changed_by_overrides():
    with pytest.raises(dataclasses.FrozenInstanceError):
        DEFAULT.w_win = 0
    with pytest.raises(TypeError):
        DEFAULT.skills["Beginner"] = None
    planner = noise_free()
    assert planner.skill("Beginner").aim_sigma_deg == 0
    assert DEFAULT.skill("Beginner").aim_sigma_deg == 1.5
