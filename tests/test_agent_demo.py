from pathlib import Path

import pytest

from agent.demo import main

FIXTURE = Path(__file__).parent / "fixtures" / "simple_cut.json"


def test_demo_prints_a_recommendation_and_explanation(capsys):
    assert main([str(FIXTURE), "--skill", "Advanced"]) == 0
    out = capsys.readouterr().out
    assert "=== Advanced" in out and "best:" in out and "Success" in out


def test_demo_saves_a_picture(tmp_path):
    pytest.importorskip("matplotlib")
    out = tmp_path / "shot.png"
    assert main([str(FIXTURE), "--skill", "Beginner", "--save", str(out)]) == 0
    assert out.stat().st_size > 0
