"""Persistent, bounded Wikipedia research jobs."""

import asyncio
import json
import logging

from db.connection import get_connection

logger = logging.getLogger(__name__)


def requeue_interrupted_jobs() -> None:
    with get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("UPDATE research_jobs SET status = 'queued' WHERE status = 'running'")
        conn.commit()
        cursor.close()


def _claim_job() -> tuple | None:
    with get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute(
            "SELECT id, topic, comprehensive FROM research_jobs "
            "WHERE status = 'queued' ORDER BY id LIMIT 1 FOR UPDATE"
        )
        job = cursor.fetchone()
        if job:
            cursor.execute("UPDATE research_jobs SET status = 'running', error = NULL WHERE id = %s", (job[0],))
        conn.commit()
        cursor.close()
    return job


def _choose_links(manager, topic: str, links: list[str], limit: int) -> list[str]:
    from models import ChatMessage
    from workers.enrichment import _parse_string_list
    prompt = (
        f"Wähle bis zu {limit} passende Wikipedia-Artikeltitel zum Thema {topic!r}. "
        "Verwende ausschließlich Titel aus dieser Liste. Antworte nur mit einem JSON-Array:\n"
        + json.dumps(links[:200], ensure_ascii=False)
    )
    raw = manager.chat_completion("main", [ChatMessage(role="user", content=prompt)], temperature=0.0, max_tokens=512)
    choices = _parse_string_list(raw)
    available = set(links[:200])
    return list(dict.fromkeys(title for title in choices if title in available))[:limit]


def run_next_job(manager) -> bool:
    if not manager.is_ready("main"):
        return False
    job = _claim_job()
    if not job:
        return False
    job_id, topic, comprehensive = job
    try:
        from tools.wikipedia import research_article
        from workers.enrichment import _get_or_create_cache_id, _store_chunks_for_result

        pending = [(topic, 0)]
        seen: set[str] = set()
        max_articles = 9 if comprehensive else 4
        max_depth = 2 if comprehensive else 1
        while pending and len(seen) < max_articles:
            title, depth = pending.pop(0)
            article = research_article(title)
            if article is None:
                if depth == 0:
                    raise ValueError("Kein Wikipedia-Artikel zu diesem Thema gefunden.")
                continue
            canonical_title = article["title"]
            if canonical_title in seen:
                continue
            seen.add(canonical_title)
            cache_id = _get_or_create_cache_id(article)
            if cache_id is None:
                raise RuntimeError("Die Quelle konnte nicht gespeichert werden.")
            _store_chunks_for_result(cache_id, article)
            with get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute(
                    "INSERT IGNORE INTO research_job_articles (job_id, cache_id) VALUES (%s, %s)",
                    (job_id, cache_id),
                )
                conn.commit()
                cursor.close()
            if depth < max_depth and article.get("links"):
                links = _choose_links(manager, topic, article["links"], max_articles - len(seen))
                pending.extend((link, depth + 1) for link in links if link not in seen)
        status, error = "completed", None
    except Exception as exc:
        logger.exception("Research job %d failed", job_id)
        status, error = "failed", str(exc)[:500]
    with get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("UPDATE research_jobs SET status = %s, error = %s WHERE id = %s", (status, error, job_id))
        conn.commit()
        cursor.close()
    return True


async def research_loop(manager) -> None:
    while True:
        try:
            await asyncio.to_thread(run_next_job, manager)
        except Exception:
            logger.exception("Research job worker failed")
        await asyncio.sleep(20)
