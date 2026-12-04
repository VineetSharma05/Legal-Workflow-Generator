"""Offline tests for the Postgres response cache and the cached replay in /api/chat/stream."""

import asyncio
import json

import app
from legal_workflow_generator.agent import response_cache


def _good_state(**overrides):
    state = {
        "query": "How do I comply?",
        "stitched_answer": "LEGAL COMPLIANCE WORKFLOW\nGive a notice.",
        "abstain": False,
        "llm_error": "",
        "scope_error": "",
        "domain_results": [{"domain": "data_protection", "grade": "sufficient", "steps": []}],
        "groundedness_grade": "grounded",
        "trace": ["classify → data_protection", "stitch → done"],
    }
    state.update(overrides)
    return state


def _read_events(response):
    """Drain a StreamingResponse (Starlette wraps sync generators in an async iterator) into (event, data) pairs."""
    async def drain():
        return [chunk async for chunk in response.body_iterator]

    body = "".join(c if isinstance(c, str) else c.decode() for c in asyncio.run(drain()))
    events = []
    for frame in body.strip().split("\n\n"):
        lines = frame.split("\n")
        events.append((lines[0][len("event: "):], json.loads(lines[1][len("data: "):])))
    return events


# ── keys ─────────────────────────────────────────────────────────────────────
def test_cache_key_ignores_case_whitespace_and_trailing_punctuation():
    opts = dict(provider="gemini", top_k=8, verify_claims=True, as_of=None)
    assert response_cache.cache_key("How do I  comply?", **opts) == response_cache.cache_key(" how do i comply ", **opts)


def test_cache_key_differs_by_settings():
    base = dict(provider="gemini", top_k=8, verify_claims=True, as_of=None)
    key = response_cache.cache_key("q", **base)
    assert key != response_cache.cache_key("q", **{**base, "top_k": 4})
    assert key != response_cache.cache_key("q", **{**base, "provider": "groq"})
    assert key != response_cache.cache_key("q", **{**base, "as_of": "2025-01-01"})


# ── what gets cached ─────────────────────────────────────────────────────────
def test_answers_and_abstentions_are_cacheable_but_llm_outages_are_not():
    assert response_cache.is_cacheable(_good_state())
    assert response_cache.is_cacheable(_good_state(abstain=True, stitched_answer="", answer="I was unable to..."))
    assert response_cache.is_cacheable(_good_state(abstain=True, scope_error="future year"))
    assert not response_cache.is_cacheable(_good_state(abstain=True, llm_error="gemini: 429"))
    assert not response_cache.is_cacheable(_good_state(stitched_answer=""))
    assert not response_cache.is_cacheable(_good_state(domain_results=[{"grade": "error"}]))
    assert not response_cache.is_cacheable(_good_state(groundedness_grade="unverified"))
    assert not response_cache.is_cacheable(_good_state(trace=["[tax] ERROR → LLM unavailable: timeout"]))


# ── stream endpoint ──────────────────────────────────────────────────────────
def test_stream_miss_runs_pipeline_and_stores(monkeypatch):
    updates = [{"classify_query": {"intent": "workflow", "domain": "data_protection", "trace": ["classify"]}},
               {"stitch_answer": _good_state()}]
    stored = {}
    monkeypatch.setattr(app.response_cache, "lookup", lambda key: None)
    monkeypatch.setattr(app.response_cache, "store_in_background", lambda key, **kw: stored.update(key=key, **kw))
    monkeypatch.setattr(app.graph, "stream", lambda *a, **kw: iter(updates))

    events = _read_events(app.chat_stream(app.ChatRequest(query="How do I comply?")))

    assert [e for e, _ in events] == ["stage", "stage", "done"]
    assert stored["query"] == "How do I comply?"
    assert [e["node"] for e in stored["stage_events"]] == ["classify_query", "stitch_answer"]
    assert stored["final_payload"] == events[-1][1]
    assert stored["final_state"]["trace"] == _good_state()["trace"]


def test_stream_stores_abstention(monkeypatch):
    stored = []
    monkeypatch.setattr(app.response_cache, "lookup", lambda key: None)
    monkeypatch.setattr(app.response_cache, "store_in_background", lambda key, **kw: stored.append(kw))
    abstained = _good_state(abstain=True, stitched_answer="", answer="I was unable to provide a reliable answer")
    monkeypatch.setattr(app.graph, "stream", lambda *a, **kw: iter([{"abstain": abstained}]))

    events = _read_events(app.chat_stream(app.ChatRequest(query="q")))

    assert len(stored) == 1
    assert stored[0]["final_payload"]["abstained"] is True
    assert events[-1][1]["abstained"] is True


def test_stream_does_not_store_llm_outage(monkeypatch):
    stored = []
    monkeypatch.setattr(app.response_cache, "lookup", lambda key: None)
    monkeypatch.setattr(app.response_cache, "store_in_background", lambda key, **kw: stored.append(key))
    outage = _good_state(abstain=True, llm_error="gemini: 503", trace=["classify → LLM unavailable"])
    monkeypatch.setattr(app.graph, "stream", lambda *a, **kw: iter([{"abstain": outage}]))

    _read_events(app.chat_stream(app.ChatRequest(query="q")))

    assert stored == []


def test_stream_hit_replays_without_running_pipeline(monkeypatch):
    stage = {"node": "classify_query", "pipeline": {"settings": {"as_of": "2000-01-01"}}, "trace": ["classify"]}
    final = {"answer": "cached answer", "settings": {"as_of": "2000-01-01"},
             "pipeline": {"settings": {"as_of": "2000-01-01"}}, "trace": ["classify"]}
    sleeps = []

    def no_pipeline(*a, **kw):
        raise AssertionError("pipeline must not run on a cache hit")

    monkeypatch.setattr(app.response_cache, "lookup", lambda key: {"stage_events": [stage, stage],
                                                                   "final_payload": final})
    monkeypatch.setattr(app.graph, "stream", no_pipeline)
    monkeypatch.setattr(app.time, "sleep", sleeps.append)

    events = _read_events(app.chat_stream(app.ChatRequest(query="q")))

    assert [e for e, _ in events] == ["stage", "stage", "done"]
    assert sleeps == [app.REPLAY_DELAY, app.REPLAY_DELAY]
    done = events[-1][1]
    assert done["answer"] == "cached answer"
    # Settings are refreshed to this request's, so a replay carries today's as_of like a live run would.
    assert done["settings"]["as_of"] != "2000-01-01"
    assert done["pipeline"]["settings"] == done["settings"]
    assert events[0][1]["pipeline"]["settings"] == done["settings"]


def test_lookup_returns_none_when_database_is_unreachable(monkeypatch):
    def boom():
        raise OSError("connection refused")

    monkeypatch.setattr(response_cache, "_connect", boom)
    assert response_cache.lookup("anything") is None
    response_cache.store("anything", query="q", settings={}, stage_events=[], final_payload={}, final_state={})
