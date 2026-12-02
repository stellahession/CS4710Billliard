"""The Streamlit app, run without a browser. Vision and agent are fakes, so these tests don't
depend on which real modules are on the branch."""
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from app import stubs
from core.state import Ball, TableState

APP = str(Path(__file__).resolve().parents[1] / "app" / "app.py")


def fake_detect(path):
    return TableState([Ball(0, 0.5, 0.5), Ball(3, 1.5, 0.5)])


@pytest.fixture
def app(monkeypatch):
    monkeypatch.setitem(sys.modules, "vision.detect", SimpleNamespace(detect=fake_detect))
    monkeypatch.setitem(sys.modules, "agent.recommend", SimpleNamespace(
        recommend=stubs.recommend, ghost_point=stubs.ghost_point))
    monkeypatch.setitem(sys.modules, "agent.explain", SimpleNamespace(
        explain=lambda rec, skill: f"Advice for {skill}"))
    return AppTest.from_file(APP, default_timeout=30)


def click(at, label):
    next(b for b in at.button if b.label == label).click()
    at.run()
    assert not at.exception


def upload(monkeypatch):
    png = (b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01\x08\x06\x00\x00\x00"
           b"\x1f\x15\xc4\x89\x00\x00\x00\rIDATx\x9cc\xf8\xff\xff?\x00\x05\xfe\x02\xfe\xa75\x81\x84"
           b"\x00\x00\x00\x00IEND\xaeB`\x82")
    file = SimpleNamespace(name="test_app_upload.png", getvalue=lambda: png)
    monkeypatch.setattr(st, "file_uploader", lambda *args, **kwargs: file)


def test_recommend_shows_the_explanation_and_pocket_names(app):
    app.run()
    click(app, "Random")
    click(app, "Recommend")
    text = [m.value for m in app.markdown]
    assert "Advice for Intermediate" in text
    alternatives = [t for t in text if t.startswith("Alternative")]
    assert alternatives and all("corner" in t or "side pocket" in t for t in alternatives)
    assert not app.warning


@pytest.mark.parametrize("change", [
    lambda at: at.select_slider[0].set_value("Beginner"),
    lambda at: at.radio[0].set_value("stripes"),
])
def test_changing_the_player_clears_the_old_recommendation(app, change):
    app.run()
    click(app, "Random")
    click(app, "Recommend")
    app.run()
    assert app.metric                   # an unrelated rerun keeps it
    change(app).run()
    assert not app.metric
    assert "Click Recommend" in app.info[0].value


def test_detected_table_is_loaded_with_a_group_reminder(app, monkeypatch):
    upload(monkeypatch)
    app.run()
    click(app, "Detect balls")
    assert app.session_state.state == fake_detect("")
    assert "Pick your group" in app.info[0].value
    app.radio[0].set_value("solids").run()
    assert not app.info


def test_bad_screenshot_shows_an_error_and_keeps_the_table(app, monkeypatch):
    def fail(path):
        raise ValueError("Could not find the blue pool table.")
    monkeypatch.setitem(sys.modules, "vision.detect", SimpleNamespace(detect=fail))
    upload(monkeypatch)
    app.run()
    before = app.session_state.state
    click(app, "Detect balls")
    assert "Could not find the blue pool table." in app.error[0].value
    assert app.session_state.state == before


def test_missing_module_shows_a_warning_and_still_works(app, monkeypatch):
    monkeypatch.setitem(sys.modules, "agent.recommend", None)      # makes the import fail
    app.run()
    assert "agent" in app.warning[0].value and "vision" not in app.warning[0].value
    click(app, "Random")
    click(app, "Recommend")
    assert any("Stand-in advice" in m.value for m in app.markdown)
