"""Offline tests: made-up guide text and a scripted model, so no key or network."""
import sys
from pathlib import Path

import dspy
import pytest
from dspy.utils import DummyLM
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))
import guide
from rag import NOT_FOUND, OcarinaGuide

HTML = """<div class="mw-parser-output"><p>Intro words.</p>
<div class="mw-heading"><h2 id="Boss">Boss: Mudwing</h2><span class="mw-editsection">[edit]</span></div>
<p>Hit Mudwing with <a>bomb</a>s, then press <img alt="A">.</p>
<ul><li>First step<ul><li>nested step</li></ul></li></ul>
<table><tr><th>Item</th><th>Price</th></tr><tr><td>Lantern</td><td>40</td></tr></table>
<table><tr><td><h3><span class="mw-headline" id="Shop_x">Shop</span></h3><p>Sells ropes.</p></td></tr></table></div>"""
PASSAGES = guide.parse_page(guide.BOOK + "/Mud Cave", HTML)
FILLER = [guide.Passage("Other", f"S{i}", "u", f"unrelated filler number{i}") for i in range(8)]
INDEX = guide.GuideIndex(PASSAGES + FILLER)


def test_parse():
    assert [p.section for p in PASSAGES] == ["", "Boss: Mudwing", "Shop"]
    boss = PASSAGES[1]
    assert "bombs, then press A ." in boss.text and "[edit]" not in boss.text
    assert "Lantern | 40" in boss.text and boss.text.count("nested step") == 1
    assert boss.url.endswith("/Mud_Cave#Boss") and PASSAGES[2].url.endswith("#Shop_x")


def test_long_text_is_split_without_loss():
    chunks = list(guide._chunks(["w " * 500, "x " * 10]))
    assert sum(len(c.split()) for c in chunks) == 510
    assert max(len(c.split()) for c in chunks) <= guide.MAX_WORDS


def test_search():
    assert INDEX.search(["how do I beat Mudwing"])[0].section == "Boss: Mudwing"
    assert INDEX.search(["zzzz"]) == []


def ask(**reply):
    script = [{"queries": '["Mudwing"]'}, reply]
    with dspy.context(lm=DummyLM(script)):
        return OcarinaGuide(INDEX)(question="How do I beat Mudwing?")


def test_answer_has_source():
    result = ask(in_guide="True", answer="Use bombs.", sources="[1, 99]")
    assert result.answer == "Use bombs." and [p.section for p in result.sources] == ["Boss: Mudwing"]


@pytest.mark.parametrize("in_guide,sources", [("False", "[1]"), ("True", "[]"), ("True", "[99]")])
def test_ungrounded_answer_is_dropped(in_guide, sources):
    assert ask(in_guide=in_guide, answer="Made up.", sources=sources).answer == NOT_FOUND


def test_download_follows_pagination(monkeypatch, tmp_path):
    def fake_get(session, **params):
        if params["action"] == "parse":
            return {"parse": {"text": HTML}}
        start = 0 if "apcontinue" not in params else 5
        data = {"query": {"allpages": [{"title": f"{guide.BOOK}/P{i}"} for i in range(start, start + 5)]}}
        return data if start else data | {"continue": {"apcontinue": "x", "continue": "-||"}}
    monkeypatch.setattr(guide, "_get", fake_get)
    monkeypatch.setattr(guide.time, "sleep", lambda s: None)
    monkeypatch.setattr(guide, "CACHE", tmp_path / "data" / "guide.json")
    assert len(guide.download()) == 33 and guide.load() == guide.download()


def test_ui(monkeypatch):
    monkeypatch.setattr(guide, "load", lambda: PASSAGES + FILLER)
    script = [{"queries": '["Mudwing"]'}, {"in_guide": "True", "answer": "Use bombs.", "sources": "[1]"}]
    monkeypatch.setattr(dspy, "LM", lambda *a, **k: DummyLM(script))
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
    assert not app.exception
    app.chat_input[0].set_value("How do I beat Mudwing?").run()
    assert not app.exception and not app.error
    assert [m["content"] for m in app.session_state.messages] == ["How do I beat Mudwing?", "Use bombs."]
    assert any("Boss: Mudwing" in m.value for m in app.markdown)
    app.button[0].click().run()
    assert app.session_state.messages == [] and not app.exception
