"""v6 changes (behind settings, off by default)."""
import pytest

import legal_workflow_generator.agent.nodes as nodes
from legal_workflow_generator.agent.models import DomainResult, Step
from legal_workflow_generator.agent.settings import RunSettings, _CURRENT


@pytest.fixture
def settings():
    def use(**kw):
        _CURRENT.set(RunSettings(**kw))
    yield use
    _CURRENT.set(None)


def test_defaults_off_and_parsed():
    assert (RunSettings().cover_suggested, RunSettings().ground_fallback) == (False, False)
    s = RunSettings.from_config({"configurable": {"cover_suggested": "true", "ground_fallback": "1"}})
    assert (s.cover_suggested, s.ground_fallback) == (True, True)


def _state():
    r = DomainResult(domain="taxation", grade="sufficient", summary=["an unsupported summary"],
                     docs=[{"provision_id": "a_sec_1", "title": "A"}, {"provision_id": "a_sec_2", "title": "B"}],
                     steps=[Step("do x", "a_sec_1", verdict="entailed"), Step("do y", "a_sec_2", verdict="partial")])
    r.cited = ["a_sec_1", "a_sec_2"]
    return {"query": "q", "domain": "taxation", "all_domains": ["taxation"], "trace": [], "as_of": "2026-10-15",
            "answer": "old", "retrieved_docs": [{"provision_id": "a_sec_1"}, {"provision_id": "a_sec_2"}],
            "domain_results": [r.to_dict()], "verified_citations": ["a_sec_1", "a_sec_2"]}


def test_entailed_only_keeps_entailed_steps():
    st = _state()
    assert nodes._entailed_only(st)
    assert "do x" in st["answer"] and "do y" not in st["answer"] and "unsupported summary" not in st["answer"]
    assert st["verified_citations"] == ["a_sec_1"]


def test_ground_fallback_regrades(settings, monkeypatch):
    settings(ground_fallback=True)
    grades = iter(["not_grounded", "grounded"])
    monkeypatch.setattr(nodes, "_groundedness", lambda s: ({"groundedness_grade": next(grades),
                                                            "groundedness_reason": ""}, "g"))
    monkeypatch.setattr(nodes, "_answerability", lambda s: ({"answerability_grade": "answers"}, "a"))
    st = nodes.grade_parallel(_state(), {"configurable": {"ground_fallback": True}})
    assert st["groundedness_grade"] == "grounded" and "do y" not in st["answer"]


def test_ground_fallback_off_keeps_refusal(settings, monkeypatch):
    settings()
    monkeypatch.setattr(nodes, "_groundedness", lambda s: ({"groundedness_grade": "not_grounded"}, "g"))
    monkeypatch.setattr(nodes, "_answerability", lambda s: ({"answerability_grade": "answers"}, "a"))
    st = nodes.grade_parallel(_state())
    assert st["groundedness_grade"] == "not_grounded" and st["answer"] == "old"


def test_rotation_raises_transient_error_over_dead_key():
    from legal_workflow_generator.agent import gemini_client as gc

    class Fake:
        def __init__(self, msg): self.models = self; self.msg = msg
        def generate_content(self, *a, **k): raise RuntimeError(self.msg)
    c = gc.RotatingGeminiClient(keys=["a", "b"])
    c._clients = {0: Fake("503 UNAVAILABLE high demand"), 1: Fake("403 PERMISSION_DENIED free tier")}
    with pytest.raises(RuntimeError, match="503"):
        c.models.generate_content(model="m", contents="x")
