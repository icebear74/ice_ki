"""
Enrichment-Worker – Background Knowledge Enrichment Loop.

Für passende Erinnerungen ermittelt das Hintergrundmodell kurze Themen,
ruft Wikipedia-Artikel und ausgewählte verlinkte Artikel ab und verknüpft
die Quellen mit der Erinnerung. Im integrierten Deployment läuft das Modell
auf der CPU. Fehlerhafte Abrufe bleiben für einen späteren Versuch vorgemerkt.

Konfiguration
-------------
MAX_ENRICHMENTS_PER_RUN     – wie viele Einträge pro Durchlauf verarbeitet werden
MAX_WIKI_QUERIES_PER_FACT   – maximale Wikipedia-Abfragen pro Fakt
MIN_IMPORTANCE_TO_ENRICH    – minimale Wichtigkeit für Anreicherung
ENRICHMENT_INTERVAL_SECONDS – Pause zwischen zwei Läufen (Standard: 5 Minuten)
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from llm_manager import LLMManager

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Konfiguration
# ---------------------------------------------------------------------------
MAX_ENRICHMENTS_PER_RUN: int = 5
MAX_WIKI_QUERIES_PER_FACT: int = 3
MAX_WIKI_RESULTS_PER_TERM: int = 3  # Wikipedia results fetched per search term
MIN_IMPORTANCE_TO_ENRICH: float = 0.5
ENRICHMENT_INTERVAL_SECONDS: int = 5 * 60
MAX_RELATED_ARTICLES: int = 3

_ENRICHABLE_CATEGORIES = {"preference", "hobby", "personal", "experience"}
_ENRICHABLE_RELATION_TYPES = {"partner", "family", "colleague"}

_SEARCH_TERMS_PROMPT = """\
You are a knowledge assistant. Given a personal fact about a user, output a \
JSON array of up to {max_terms} Wikipedia search terms (in German) that are \
most relevant for enriching that fact with background knowledge.

Rules:
- Output ONLY the JSON array – no prose, no markdown fences.
- Each term must be an exact short topic phrase from the fact itself (1-4 words).
- Never include a person's name, pronouns, personal details, or the user's identity.
- For medical facts return only the condition name, never the surrounding personal statement.
- Example: "Mag Achterbahnen im Europa-Park" -> ["Achterbahnen", "Europa-Park"].
- If no Wikipedia enrichment makes sense, output an empty array: []

Fact: {fact}
"""

_RELATED_TERMS_PROMPT = """\
Choose up to {max_terms} Wikipedia article titles from the list that give useful \
background about the topic "{topic}". For a theme park prefer individual rides \
and roller coasters; for a medical condition prefer relevant general medical \
topics. Select only exact titles from the list. Return only a JSON array, or [].

Article titles: {titles}
"""

_KEYWORDS_PROMPT = """\
Extract 5-10 concise German keywords from the following Wikipedia summary that \
describe its main topics. Output them as a comma-separated list only – no prose.

Summary: {summary}
"""

def _parse_string_list(raw: str) -> list[str]:
    raw = re.sub(r"<think>.*?(?:</think>|$)", "", raw, flags=re.DOTALL).strip()
    if raw.startswith("```"):
        raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.IGNORECASE).strip()
    result = json.loads(raw)
    if not isinstance(result, list) or not all(isinstance(item, str) for item in result):
        raise ValueError("Research model must return an array of strings")
    return result


# ---------------------------------------------------------------------------
# Core enrichment logic (synchronous, runs in a thread)
# ---------------------------------------------------------------------------

def enrich_pending_memories(llm_manager: "LLMManager") -> None:
    """Load pending memories and enrich them with Wikipedia knowledge.

    Designed to be called from a background thread / asyncio executor.
    Never raises – all errors are logged.
    """
    if os.environ.get("ICE_BACKGROUND_RESEARCH", "1") != "1":
        logger.info("Background research disabled.")
        return
    if not llm_manager.is_ready("main"):
        logger.info("Enrichment skipped – main model not loaded.")
        return

    # Check if the main model lock is currently held (busy during inference).
    # We do a non-blocking acquire; if it fails the model is in use.
    handle = getattr(llm_manager, "_models", {}).get("main")
    model_lock = getattr(llm_manager, "lock", None) or getattr(handle, "lock", None)
    if model_lock is not None and not model_lock.acquire(blocking=False):
        logger.info("Enrichment skipped – main model is busy.")
        return
    if model_lock is not None:
        model_lock.release()

    try:
        _run_enrichment(llm_manager)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Enrichment loop error: %s", exc)


def _run_enrichment(llm_manager: "LLMManager") -> None:
    """Fetch pending memories and enrich them (user_memory + relation_memory)."""
    from db.connection import get_connection  # noqa: PLC0415

    # ── user_memory enrichment ─────────────────────────────────────────────
    with get_connection() as conn:
        cursor = conn.cursor()
        placeholders = ",".join(["%s"] * len(_ENRICHABLE_CATEGORIES))
        cursor.execute(
            f"SELECT id, content, category FROM user_memory "  # noqa: S608
            f"WHERE research_version < 1 "
            f"AND category IN ({placeholders}) "
            f"AND importance >= %s "
            f"AND (expires_at IS NULL OR expires_at > NOW()) "
            f"ORDER BY research_attempted_at IS NOT NULL, research_attempted_at, id "
            f"LIMIT %s",
            (*_ENRICHABLE_CATEGORIES, MIN_IMPORTANCE_TO_ENRICH, MAX_ENRICHMENTS_PER_RUN),
        )
        rows = cursor.fetchall()
        cursor.close()

    if rows:
        logger.info("Enrichment: processing %d user_memory entr%s.", len(rows), "y" if len(rows) == 1 else "ies")
    else:
        logger.info("Enrichment: no pending user_memory entries found.")

    for memory_id, content, category in rows:
        success = False
        try:
            with get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute(
                    "UPDATE user_memory SET research_attempted_at = NOW() "
                    "WHERE id = %s AND BINARY content = BINARY %s",
                    (memory_id, content),
                )
                conn.commit()
                cursor.close()
            success = _enrich_single(llm_manager, memory_id, content)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Enrichment failed for memory id=%d: %s", memory_id, exc)
            continue

        if not success:
            continue

        # Mark as enriched only when the LLM+Wikipedia step completed without error
        try:
            from db.connection import get_connection as _gc  # noqa: PLC0415
            with _gc() as conn:
                cursor = conn.cursor()
                cursor.execute(
                    "UPDATE user_memory SET enriched = TRUE, enriched_at = NOW(), research_version = 1 "
                    "WHERE id = %s AND BINARY content = BINARY %s",
                    (memory_id, content),
                )
                conn.commit()
                cursor.close()
        except Exception as exc:  # noqa: BLE001
            logger.warning("Could not mark memory id=%d as enriched: %s", memory_id, exc)

    # ── relation_memory enrichment (close relations only) ──────────────────
    _run_relation_enrichment(llm_manager)


def _run_relation_enrichment(llm_manager: "LLMManager") -> None:
    """Enrich relation_memory entries for close relations (partner/family/colleague)."""
    try:
        from db.connection import get_connection  # noqa: PLC0415
        rel_placeholders = ",".join(["%s"] * len(_ENRICHABLE_RELATION_TYPES))
        cat_placeholders = ",".join(["%s"] * len(_ENRICHABLE_CATEGORIES))
        with get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                f"SELECT rm.id, rm.content, rm.category "  # noqa: S608
                f"FROM relation_memory rm "
                f"JOIN relations r ON r.id = rm.relation_id "
                f"WHERE rm.enriched = FALSE "
                f"AND r.relation_type IN ({rel_placeholders}) "
                f"AND rm.category IN ({cat_placeholders}) "
                f"AND rm.importance >= %s "
                f"AND (rm.expires_at IS NULL OR rm.expires_at > NOW()) "
                f"LIMIT %s",
                (
                    *_ENRICHABLE_RELATION_TYPES,
                    *_ENRICHABLE_CATEGORIES,
                    MIN_IMPORTANCE_TO_ENRICH,
                    MAX_ENRICHMENTS_PER_RUN,
                ),
            )
            rows = cursor.fetchall()
            cursor.close()
    except Exception as exc:  # noqa: BLE001
        logger.warning("Enrichment: could not query relation_memory: %s", exc)
        return

    if not rows:
        logger.info("Enrichment: no pending relation_memory entries found.")
        return

    logger.info("Enrichment: processing %d relation_memory entr%s.", len(rows), "y" if len(rows) == 1 else "ies")

    for rm_id, content, category in rows:
        success = False
        try:
            success = _enrich_relation_single(llm_manager, rm_id, content)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Enrichment failed for relation_memory id=%d: %s", rm_id, exc)
            continue

        if not success:
            continue

        try:
            from db.connection import get_connection as _gc  # noqa: PLC0415
            with _gc() as conn:
                cursor = conn.cursor()
                cursor.execute(
                    "UPDATE relation_memory SET enriched = TRUE, enriched_at = NOW() WHERE id = %s",
                    (rm_id,),
                )
                conn.commit()
                cursor.close()
        except Exception as exc:  # noqa: BLE001
            logger.warning("Could not mark relation_memory id=%d as enriched: %s", rm_id, exc)


def _enrich_relation_single(llm_manager: "LLMManager", rm_id: int, content: str) -> bool:
    """Enrich a single relation_memory entry with Wikipedia knowledge.

    Links results via relation_knowledge_link instead of memory_knowledge_link.
    Returns True on success, False on error.
    """
    from models import ChatMessage  # noqa: PLC0415
    from tools.wikipedia import wiki_search  # noqa: PLC0415

    prompt = _SEARCH_TERMS_PROMPT.format(
        max_terms=MAX_WIKI_QUERIES_PER_FACT,
        fact=content,
    )
    try:
        raw = llm_manager.chat_completion(
            model_name="main",
            messages=[ChatMessage(role="user", content=prompt)],
            temperature=0.0,
            max_tokens=512,
        )
        raw = re.sub(r"<think>.*?(?:</think>|$)", "", raw, flags=re.DOTALL).strip()
        if not raw:
            search_terms: list[str] = []
        else:
            search_terms = json.loads(raw)
            if not isinstance(search_terms, list):
                search_terms = []
    except Exception as exc:  # noqa: BLE001
        logger.warning("Could not get search terms for relation_memory id=%d: %s", rm_id, exc)
        return False

    search_terms = [str(t) for t in search_terms if t][:MAX_WIKI_QUERIES_PER_FACT]
    if not search_terms:
        logger.info(
            "Enrichment: LLM returned no search terms for relation_memory id=%d – marking enriched.",
            rm_id,
        )
        return True

    wiki_hits = 0
    links_saved = 0
    for term in search_terms:
        try:
            results = wiki_search(term, limit=MAX_WIKI_RESULTS_PER_TERM)
        except Exception as exc:  # noqa: BLE001
            logger.warning("wiki_search failed for term %r (relation): %s", term, exc)
            continue

        for result in results:
            wiki_hits += 1
            cache_id = _get_or_create_cache_id(result, source_memory_id=None)
            if cache_id is None:
                continue
            _store_chunks_for_result(cache_id, result)
            if _link_relation_memory_to_cache(rm_id, cache_id):
                links_saved += 1
            _fill_cache_keywords(llm_manager, cache_id, result.get("summary", ""))

    if wiki_hits > 0 and links_saved == 0:
        logger.warning(
            "Enrichment: %d hit(s) found but no relation links saved for relation_memory id=%d.",
            wiki_hits, rm_id,
        )
        return False

    return True


def _link_relation_memory_to_cache(rm_id: int, cache_id: int) -> bool:
    """Insert a relation_knowledge_link row (ignore duplicates)."""
    try:
        from db.connection import get_connection  # noqa: PLC0415
        with get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                "INSERT IGNORE INTO relation_knowledge_link (memory_id, cache_id) "
                "VALUES (%s, %s)",
                (rm_id, cache_id),
            )
            conn.commit()
            affected = cursor.rowcount
            cursor.close()
        if affected == 0:
            logger.debug(
                "_link_relation_memory_to_cache: link rm_id=%d ↔ cache_id=%d already exists.",
                rm_id, cache_id,
            )
        return True
    except Exception as exc:  # noqa: BLE001
        logger.error("_link_relation_memory_to_cache error (rm_id=%d, cache_id=%d): %s", rm_id, cache_id, exc)
        return False


def _enrich_single(llm_manager: "LLMManager", memory_id: int, content: str) -> bool:
    """Fetch grounded topics and a small set of related public articles."""
    from models import ChatMessage  # noqa: PLC0415
    from tools.wikipedia import research_article  # noqa: PLC0415

    def ask(prompt: str) -> list[str]:
        raw = llm_manager.chat_completion(
            model_name="main", messages=[ChatMessage(role="user", content=prompt)],
            temperature=0.0, max_tokens=512,
        )
        return _parse_string_list(raw)

    terms = ask(_SEARCH_TERMS_PROMPT.format(
        max_terms=MAX_WIKI_QUERIES_PER_FACT, fact=content,
    ))
    # Never send the full personal statement or model-invented terms.
    def normalize(text: str) -> str:
        return re.sub(r"[^\w]+", " ", text.casefold()).strip()

    normalized_fact = normalize(content)
    grounded_terms = [
        term.strip() for term in terms
        if 2 <= len(term.strip()) <= 80
        and len(term.split()) <= 4
        and normalize(term)
        and normalize(term) != normalized_fact
        and f" {normalize(term)} " in f" {normalized_fact} "
    ]
    if terms and not grounded_terms:
        raise ValueError("Small model returned no search terms grounded in the memory")
    terms = list(dict.fromkeys(grounded_terms))[:MAX_WIKI_QUERIES_PER_FACT]
    seen: set[str] = set()

    def save_article(article: dict) -> None:
        cache_id = _get_or_create_cache_id(article, memory_id)
        if cache_id is None or not _link_memory_to_cache(memory_id, cache_id, content):
            raise RuntimeError(f"Unable to link research to memory {memory_id}")
        _store_chunks_for_result(cache_id, article)

    for term in terms:
        article = research_article(term)
        if article is None:
            continue
        if article["title"] in seen:
            continue
        seen.add(article["title"])
        save_article(article)
        links = article.get("links", [])[:200]
        if not links:
            continue
        selected = ask(_RELATED_TERMS_PROMPT.format(
            max_terms=MAX_RELATED_ARTICLES, topic=article["title"],
            titles=json.dumps(links, ensure_ascii=False),
        ))
        for title in list(dict.fromkeys(t for t in selected if t in links))[:MAX_RELATED_ARTICLES]:
            if title in seen:
                continue
            related = research_article(title)
            if related is not None and related["title"] not in seen:
                seen.add(related["title"])
                save_article(related)
    return True


def _get_or_create_cache_id(entry: dict, source_memory_id: int | None = None) -> int | None:
    """Return the wiki_cache.id for *entry*, inserting if needed.

    *source_memory_id* is stored on first insert (ignored on cache hit) so the
    entry can be traced back to the memory that triggered the enrichment.
    """
    try:
        from db.connection import get_connection  # noqa: PLC0415
        title = entry.get("title", "")
        lang = entry.get("lang", "de")
        with get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                "SELECT id FROM wiki_cache WHERE title = %s AND lang = %s LIMIT 1",
                (title, lang),
            )
            row = cursor.fetchone()
            if row:
                cursor.close()
                logger.debug("wiki_cache hit for %r (id=%d)", title, row[0])
                return row[0]
            cursor.execute(
                "INSERT INTO wiki_cache (title, query, summary, full_text, source_url, lang, fetched_at, source_memory_id) "
                "VALUES (%s, %s, %s, %s, %s, %s, NOW(), %s)",
                (
                    title,
                    entry.get("query", ""),
                    entry.get("summary", ""),
                    entry.get("full_text", "") or "",
                    entry.get("source_url", ""),
                    lang,
                    source_memory_id,
                ),
            )
            conn.commit()
            new_id = cursor.lastrowid
            cursor.close()
            logger.info("wiki_cache inserted %r as id=%d (source_memory_id=%s)", title, new_id, source_memory_id)
            return new_id
    except Exception as exc:  # noqa: BLE001
        logger.error("_get_or_create_cache_id error for %r: %s", entry.get("title"), exc)
        return None


def _link_memory_to_cache(memory_id: int, cache_id: int, content: str) -> bool:
    """Insert a memory_knowledge_link row (ignore duplicates).

    Returns True when a row was actually inserted (or already existed as a
    duplicate), False on DB error or when MariaDB silently swallowed an FK
    violation via INSERT IGNORE (rowcount == 0 but no exception).
    """
    try:
        from db.connection import get_connection  # noqa: PLC0415
        with get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                "INSERT INTO memory_knowledge_link (memory_id, cache_id) "
                "SELECT id, %s FROM user_memory WHERE id = %s AND BINARY content = BINARY %s "
                "ON DUPLICATE KEY UPDATE relevance = relevance",
                (cache_id, memory_id, content),
            )
            conn.commit()
            cursor.execute(
                "SELECT 1 FROM memory_knowledge_link l JOIN user_memory m ON m.id = l.memory_id "
                "WHERE l.memory_id = %s AND l.cache_id = %s AND BINARY m.content = BINARY %s",
                (memory_id, cache_id, content),
            )
            exists = cursor.fetchone() is not None
            cursor.close()
        return exists
    except Exception as exc:  # noqa: BLE001
        logger.error("_link_memory_to_cache error (memory_id=%d, cache_id=%d): %s", memory_id, cache_id, exc)
        return False


def _store_chunks_for_result(cache_id: int, result: dict) -> None:
    """Chunk and embed a wiki article, storing results in wiki_chunks (idempotent).

    Uses full_text when available; falls back to summary so that partial
    content is still indexed even when the full-text fetch failed.
    """
    article_text = result.get("full_text") or result.get("summary") or ""
    if not article_text:
        return
    try:
        from db.wiki import store_article_chunks  # noqa: PLC0415
        store_article_chunks(
            wiki_cache_id=cache_id,
            title=result.get("title", ""),
            full_text=article_text,
            lang=result.get("lang", "de"),
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning("_store_chunks_for_result error (cache_id=%d): %s", cache_id, exc)


def _fill_cache_keywords(llm_manager: "LLMManager", cache_id: int, summary: str) -> None:
    """Ask main LLM to extract keywords from *summary* and store them."""
    if not summary:
        return
    try:
        from models import ChatMessage  # noqa: PLC0415
        prompt = _KEYWORDS_PROMPT.format(summary=summary[:1000])
        keywords = llm_manager.chat_completion(
            model_name="main",
            messages=[ChatMessage(role="user", content=prompt)],
            temperature=0.0,
            max_tokens=256,
        )
        # Strip <think>…</think> reasoning blocks emitted by some models.
        keywords = re.sub(r"<think>.*?(?:</think>|$)", "", keywords, flags=re.DOTALL).strip()
        from db.connection import get_connection  # noqa: PLC0415
        with get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                "UPDATE wiki_cache SET keywords = %s WHERE id = %s",
                (keywords, cache_id),
            )
            conn.commit()
            cursor.close()
    except Exception as exc:  # noqa: BLE001
        logger.warning("_fill_cache_keywords error for cache_id=%d: %s", cache_id, exc)


# ---------------------------------------------------------------------------
# Asyncio background loop
# ---------------------------------------------------------------------------

async def enrichment_loop(llm_manager: "LLMManager") -> None:
    """Async background task that runs enrichment every ENRICHMENT_INTERVAL_SECONDS.

    Register at startup with:
        asyncio.ensure_future(enrichment_loop(llm_manager))
    """
    logger.info(
        "Enrichment loop started (interval=%ds, max_per_run=%d).",
        ENRICHMENT_INTERVAL_SECONDS, MAX_ENRICHMENTS_PER_RUN,
    )
    while True:
        await asyncio.sleep(ENRICHMENT_INTERVAL_SECONDS)
        try:
            loop = asyncio.get_event_loop()
            await loop.run_in_executor(None, enrich_pending_memories, llm_manager)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Enrichment loop iteration error: %s", exc)
