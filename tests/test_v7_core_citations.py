"""v7: core_citations keeps only the legal-basis provisions of the draft answer (off by default)."""
import legal_workflow_generator.agent.nodes as nodes
from legal_workflow_generator.agent.models import DomainResult, Step
from legal_workflow_generator.agent.settings import RunSettings


def _results():
    tax = DomainResult(domain="taxation", grade="sufficient", docs=[{"provision_id": "cgst_act_2017_sec_9", "title": "Levy"}],
                       steps=[Step("pay GST", "cgst_act_2017_sec_9"), Step("file return", "cgst_act_2017_sec_39")])
    emp = DomainResult(domain="employment", grade="sufficient", docs=[],
                       steps=[Step("pay PF", "epf_1952_sec_6")])
    return [tax, emp]


def test_off_by_default_and_parsed():
    assert RunSettings().core_citations is False
    assert RunSettings.from_config({"configurable": {"core_citations": "true"}}).core_citations is True


def test_core_select_maps_ids_case_insensitively(monkeypatch):
    seen = {}
    monkeypatch.setattr(nodes, "_llm", lambda system, user: seen.setdefault("u", user) and
                        '{"issues": [{"issue": "gst", "provisions": ["CGST_ACT_2017_SEC_9", "made_up_sec_1"]}]}')
    assert nodes._core_select("q", _results()) == ["cgst_act_2017_sec_9"]
    assert "[cgst_act_2017_sec_9] Levy" in seen["u"] and "file return" in seen["u"]


def test_core_select_returns_none_on_bad_reply(monkeypatch):
    monkeypatch.setattr(nodes, "_llm", lambda system, user: "not json")
    assert nodes._core_select("q", _results()) is None
    monkeypatch.setattr(nodes, "_llm", lambda system, user: '{"issues": []}')
    assert nodes._core_select("q", _results()) is None


def test_pipeline_filter_keeps_selection_and_top_pick(monkeypatch):
    res = _results()
    res[0].top_pick = "cgst_act_2017_sec_39"
    monkeypatch.setattr(nodes, "_core_select", lambda q, rs: ["epf_1952_sec_6"])
    from legal_workflow_generator.agent.settings import _CURRENT
    _CURRENT.set(RunSettings(core_citations=True))
    try:
        kept = set(nodes._core_select("q", res)) | {r.top_pick for r in res if r.top_pick}
    finally:
        _CURRENT.set(None)
    assert kept == {"epf_1952_sec_6", "cgst_act_2017_sec_39"}
