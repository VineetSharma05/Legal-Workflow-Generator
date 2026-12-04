"""
agent/response_cache.py - Postgres-backed cache of complete /api/chat/stream generations.

After a run succeeds, its stream is saved to the `query_cache` table: the user query, the run settings,
every `stage` SSE event in order, the final `done` payload and the raw final AgentState (trace included).
When the same query comes in again with the same settings, `app.py` replays the saved events with
`RESPONSE_CACHE_REPLAY_DELAY_SECONDS` between them (config/values.py) and makes no LLM calls. The
client gets the same events and payload shape either way.

Cache key: the normalised query (case-folded, whitespace collapsed, trailing ?/./! dropped) plus the
settings that change the answer (provider, top_k, verify_claims and an explicit as_of date). Abstentions
are stored like answers. Runs that hit an LLM outage are not stored.

The cache is best-effort. If Postgres is down or a query fails, the error is logged and the request
runs the full pipeline as if the cache were empty.
"""
from __future__ import annotations

import hashlib
import json
import logging
import re
import threading

import psycopg2

import legal_workflow_generator.config.values as app_config

logger = logging.getLogger(__name__)

_TABLE_DDL = """
    CREATE TABLE IF NOT EXISTS query_cache (
        cache_key        TEXT PRIMARY KEY,
        query            TEXT NOT NULL,
        normalized_query TEXT NOT NULL,
        settings         JSONB NOT NULL,
        stage_events     JSONB NOT NULL,
        final_payload    JSONB NOT NULL,
        final_state      JSONB,
        created_at       TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        hit_count        INTEGER NOT NULL DEFAULT 0,
        last_hit_at      TIMESTAMP
    );
"""

_table_ready = False
_table_lock = threading.Lock()


def _connect():
    return psycopg2.connect(dbname=app_config.DB_NAME, user=app_config.DB_USER,
                            password=app_config.PGPASSWORD, host=app_config.DB_HOST,
                            port=app_config.DB_PORT, connect_timeout=3)


def ensure_table(cur) -> None:
    """Create the cache table if needed (also called from `main.py setup`)."""
    cur.execute(_TABLE_DDL)


def _ensure_table_once(conn) -> None:
    global _table_ready
    if _table_ready:
        return
    with _table_lock:
        if not _table_ready:
            with conn.cursor() as cur:
                ensure_table(cur)
            conn.commit()
            _table_ready = True


# ── Keys ─────────────────────────────────────────────────────────────────────
def normalize_query(query: str) -> str:
    q = re.sub(r"\s+", " ", (query or "")).strip().casefold()
    return q.rstrip("?.! ").strip()


def cache_key(query: str, *, provider: str, top_k: int, verify_claims: bool, as_of: str | None) -> str:
    """as_of is the date the client sent, not the resolved one, so a default-date entry stays valid on later days."""
    material = json.dumps({
        "q": normalize_query(query), "provider": provider, "top_k": int(top_k),
        "verify_claims": bool(verify_claims), "as_of": as_of or None,
    }, sort_keys=True)
    return hashlib.sha256(material.encode("utf-8")).hexdigest()


# ── What counts as a successful generation ──────────────────────────────────
def is_cacheable(state: dict) -> bool:
    """
    Cache answers and abstentions (including out-of-scope refusals), but never a run degraded by an LLM
    outage. An outage abstention tells the user to "try again later", so replaying it would be wrong.
    """
    if state.get("llm_error"):
        return False
    if not (state.get("stitched_answer") or state.get("answer")):
        return False
    if any(r.get("grade") == "error" for r in state.get("domain_results") or []):
        return False
    if state.get("groundedness_grade") == "unverified":
        return False
    return not any("unavailable" in str(line).lower() for line in state.get("trace") or [])


# ── Read / write ─────────────────────────────────────────────────────────────
def _to_jsonb(value) -> str:
    # Postgres JSONB rejects NUL characters, which can appear in extracted statute text.
    return json.dumps(value, default=str).replace("\\u0000", "")


def lookup(key: str) -> dict | None:
    """Return {"stage_events": [...], "final_payload": {...}} for a cached key, or None (miss / DB error)."""
    if not app_config.RESPONSE_CACHE_ENABLED:
        return None
    try:
        conn = _connect()
        try:
            _ensure_table_once(conn)
            with conn.cursor() as cur:
                cur.execute(
                    "UPDATE query_cache SET hit_count = hit_count + 1, last_hit_at = CURRENT_TIMESTAMP "
                    "WHERE cache_key = %s RETURNING stage_events, final_payload",
                    (key,),
                )
                row = cur.fetchone()
            conn.commit()
        finally:
            conn.close()
    except Exception as e:  # noqa: BLE001 — cache must never break a request
        logger.warning("Response cache lookup failed, running the pipeline instead: %s", e)
        return None
    if not row:
        return None
    return {"stage_events": row[0], "final_payload": row[1]}


def store(key: str, *, query: str, settings: dict, stage_events: list, final_payload: dict,
          final_state: dict) -> None:
    """Persist one generation. Errors are logged, never raised."""
    if not app_config.RESPONSE_CACHE_ENABLED:
        return
    try:
        conn = _connect()
        try:
            _ensure_table_once(conn)
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO query_cache
                        (cache_key, query, normalized_query, settings, stage_events, final_payload, final_state)
                    VALUES (%s, %s, %s, %s::jsonb, %s::jsonb, %s::jsonb, %s::jsonb)
                    ON CONFLICT (cache_key) DO NOTHING
                    """,
                    (key, query, normalize_query(query), _to_jsonb(settings), _to_jsonb(stage_events),
                     _to_jsonb(final_payload), _to_jsonb(final_state)),
                )
            conn.commit()
        finally:
            conn.close()
    except Exception as e:  # noqa: BLE001
        logger.warning("Response cache store failed: %s", e)


def store_in_background(key: str, **kwargs) -> None:
    """Write off the request path so the end of the SSE stream is not held up by the insert."""
    threading.Thread(target=store, args=(key,), kwargs=kwargs, daemon=True).start()


# ── Replay helpers ───────────────────────────────────────────────────────────
def with_current_settings(payload: dict, settings: dict) -> dict:
    """Swap in this request's settings (e.g. today's as_of) so a replay looks like a fresh run."""
    out = dict(payload)
    if "settings" in out:
        out["settings"] = settings
    if isinstance(out.get("pipeline"), dict):
        out["pipeline"] = {**out["pipeline"], "settings": settings}
    return out
