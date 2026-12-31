"""Reanalyse recent user messages into reviewable memory proposals."""

import asyncio
import json
import logging
import re

from db.connection import get_connection

logger = logging.getLogger(__name__)
MAX_MEMORIES = 80
MAX_MESSAGES = 100
MAX_TEXT = 12000
MAX_LINKS = 100
_CATEGORIES = {"personal", "preference", "hobby", "relationship", "experience"}


def requeue_interrupted_reviews() -> None:
    with get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("UPDATE review_jobs SET status = 'queued' WHERE status = 'running'")
        conn.commit()
        cursor.close()


def _json_response(manager, prompt: str):
    from models import ChatMessage
    raw = manager.chat_completion(
        "main", [ChatMessage(role="user", content=prompt)],
        temperature=0.0, max_tokens=512,
    )
    raw = re.sub(r"<think>.*?(?:</think>|$)", "", raw, flags=re.DOTALL).strip()
    raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.IGNORECASE).strip()
    return json.loads(raw)


def _claim():
    with get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute(
            "SELECT id, user_id, cutoff, end_at FROM review_jobs "
            "WHERE status = 'queued' ORDER BY id LIMIT 1 FOR UPDATE"
        )
        job = cursor.fetchone()
        if job:
            cursor.execute("UPDATE review_jobs SET status = 'running', error = NULL WHERE id = %s", (job[0],))
        conn.commit()
        cursor.close()
    return job


def _load_inputs(user_id: str, cutoff, end_at):
    with get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute(
            "SELECT content FROM conversation_log WHERE user_id = %s AND role = 'user' "
            "AND created_at >= %s AND created_at <= %s ORDER BY created_at, id LIMIT %s",
            (user_id, cutoff, end_at, MAX_MESSAGES + 1),
        )
        messages = [row[0] for row in cursor.fetchall()]
        cursor.execute(
            "SELECT 'user_memory', id, content, updated_at FROM user_memory "
            "WHERE user_id = %s AND is_core = FALSE AND category != 'timezone' AND updated_at >= %s AND updated_at <= %s "
            "UNION ALL SELECT 'relation_memory', rm.id, rm.content, rm.updated_at "
            "FROM relation_memory rm JOIN relations r ON r.id = rm.relation_id "
            "WHERE r.user_id = %s AND rm.updated_at >= %s AND rm.updated_at <= %s ORDER BY 1, 2 LIMIT %s",
            (user_id, cutoff, end_at, user_id, cutoff, end_at, MAX_MEMORIES + 1),
        )
        memories = cursor.fetchall()
        cursor.execute(
            "SELECT 'memory_knowledge_link', m.id, m.content, m.updated_at, w.id, w.title, w.summary "
            "FROM memory_knowledge_link l JOIN user_memory m ON m.id = l.memory_id "
            "JOIN wiki_cache w ON w.id = l.cache_id "
            "WHERE m.user_id = %s AND m.is_core = FALSE AND m.category != 'timezone' AND m.updated_at BETWEEN %s AND %s "
            "UNION ALL SELECT 'relation_knowledge_link', rm.id, rm.content, rm.updated_at, w.id, w.title, w.summary "
            "FROM relation_knowledge_link l JOIN relation_memory rm ON rm.id = l.memory_id "
            "JOIN relations r ON r.id = rm.relation_id JOIN wiki_cache w ON w.id = l.cache_id "
            "WHERE r.user_id = %s AND rm.updated_at BETWEEN %s AND %s ORDER BY 1, 2, 5 LIMIT %s",
            (user_id, cutoff, end_at, user_id, cutoff, end_at, MAX_LINKS + 1),
        )
        links = cursor.fetchall()
        cursor.close()
    if len(messages) > MAX_MESSAGES or len(memories) > MAX_MEMORIES or len(links) > MAX_LINKS or sum(map(len, messages)) > MAX_TEXT:
        raise ValueError("Zu viele Daten für einen Durchlauf. Bitte einen kürzeren Zeitraum wählen.")
    return messages, memories, links


def _proposals(manager, messages: list[str], memories: list[tuple], links: list[tuple] = ()) -> list[tuple]:
    if not messages:
        raise ValueError("Keine gespeicherten Nutzernachrichten im gewählten Zeitraum gefunden.")
    context = json.dumps(messages, ensure_ascii=False)
    if len(context) > MAX_TEXT * 2:
        raise ValueError("Die Gesprächsdaten sind für einen Durchlauf zu lang.")
    existing = json.dumps([row[2] for row in memories], ensure_ascii=False)
    if len(existing) > MAX_TEXT:
        raise ValueError("Die Erinnerungen sind für einen Durchlauf zu lang.")
    output = []
    for source, memory_id, content, updated_at in memories:
        result = _json_response(
            manager,
            "Prüfe diese gespeicherte Erinnerung ausschließlich anhand der Nutzernachrichten. "
            "Nur bei eindeutigen Belegen schlage delete oder replace vor; sonst keep. "
            "Niemals aus dem Kontext Tatsachen erfinden. "
            "Gib nur JSON zurück: {\"action\":\"keep|delete|replace\","
            "\"proposed\":\"neuer vollständiger Fakt oder leer\","
            "\"reason\":\"kurze Begründung\",\"evidence\":\"exaktes Zitat aus einer Nutzernachricht\"}. "
            f"\nErinnerung: {json.dumps(content, ensure_ascii=False)}"
            f"\nWeitere Erinnerungen: {existing}\nNutzernachrichten: {context}",
        )
        if not isinstance(result, dict) or result.get("action") not in {"keep", "delete", "replace"}:
            raise ValueError("Das CPU-Modell hat eine ungültige Analyse geliefert.")
        action = result["action"]
        if action == "keep":
            continue
        evidence = result.get("evidence", "")
        reason = result.get("reason", "")
        proposed = result.get("proposed", "")
        if not isinstance(evidence, str) or not evidence.strip() or len(evidence) > 1000 or not any(evidence in m for m in messages):
            continue
        if not isinstance(reason, str) or not reason.strip() or len(reason) > 500:
            continue
        if action == "replace" and (
            not isinstance(proposed, str) or not proposed.strip()
            or len(proposed) > 500 or proposed.strip() == content
        ):
            continue
        output.append((source, action, memory_id, None, content, proposed.strip() if action == "replace" else None,
                       None, evidence, updated_at, reason.strip()))

    changed = {(row[0], row[2]) for row in output}
    for source, memory_id, content, updated_at, cache_id, title, summary in links:
        parent_source = "user_memory" if source == "memory_knowledge_link" else "relation_memory"
        if (parent_source, memory_id) in changed:
            continue
        article = f"{title}\n{summary[:500]}"
        result = _json_response(
            manager,
            "Prüfe, ob der Wikipedia-Artikel als allgemeines Hintergrundwissen zu dieser "
            "Erinnerung passt. Entferne eine Verknüpfung nur bei klarer Unpassendheit; "
            "bei Unsicherheit behalte sie. Antworte nur als JSON: "
            '{"action":"keep|unlink","reason":"kurze Begründung"}. '
            f"\nErinnerung: {json.dumps(content, ensure_ascii=False)}"
            f"\nArtikel: {json.dumps(article, ensure_ascii=False)}",
        )
        if not isinstance(result, dict) or result.get("action") not in {"keep", "unlink"}:
            raise ValueError("Das CPU-Modell hat eine ungültige Verknüpfungsprüfung geliefert.")
        reason = result.get("reason")
        if result["action"] == "unlink" and isinstance(reason, str) and reason.strip() and len(reason) <= 500:
            output.append((source, "unlink", memory_id, cache_id, content, article,
                           None, article, updated_at, reason.strip()))

    for start in range(0, len(messages), 8):
        batch = messages[start:start + 8]
        result = _json_response(
            manager,
            "Extrahiere höchstens drei ausdrücklich vom Benutzer über sich selbst genannte, "
            "dauerhaft nützliche neue Fakten. Keine Fakten über andere Personen, keine Vermutungen. "
            "Gib nur ein JSON-Array zurück, z.B. [{\"content\":\"Mag Tee\","
            "\"category\":\"preference\",\"evidence\":\"Ich mag Tee\"}]; "
            "wenn keine neuen Fakten vorhanden sind, gib [] aus. "
            f"\nBereits gespeicherte Fakten: {existing}\nNutzernachrichten: "
            + json.dumps(batch, ensure_ascii=False),
        )
        if not isinstance(result, list):
            raise ValueError("Das CPU-Modell hat eine ungültige Extraktion geliefert.")
        for item in result[:3]:
            if not isinstance(item, dict):
                continue
            fact, category, evidence = item.get("content"), item.get("category"), item.get("evidence")
            if not isinstance(fact, str) or not fact.strip() or len(fact) > 500:
                continue
            if not isinstance(category, str) or category not in _CATEGORIES or not isinstance(evidence, str) or not evidence.strip() or len(evidence) > 1000:
                continue
            if not any(evidence in m for m in batch):
                continue
            fact = fact.strip()
            if fact.casefold() in {row[2].casefold() for row in memories}:
                continue
            if any(row[1] in {"add", "replace"} and row[5].casefold() == fact.casefold() for row in output):
                continue
            output.append(("user_memory", "add", None, None, "", fact, category, evidence, None, "Neu aus dem Gespräch extrahiert"))
    return output


def run_next_review(manager) -> bool:
    if not manager.is_ready("main"):
        return False
    job = _claim()
    if not job:
        return False
    job_id, user_id, cutoff, end_at = job
    try:
        messages, memories, links = _load_inputs(user_id, cutoff, end_at)
        candidates = _proposals(manager, messages, memories, links)
        with get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("DELETE FROM review_candidates WHERE job_id = %s", (job_id,))
            for candidate in candidates:
                cursor.execute(
                    "INSERT INTO review_candidates "
                    "(job_id, source, action, memory_id, cache_id, content, proposed_content, category, evidence, memory_updated_at, reason) "
                    "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)",
                    (job_id, *candidate),
                )
            cursor.execute(
                "UPDATE review_jobs SET status = 'completed', checked_count = %s WHERE id = %s",
                (len(memories), job_id),
            )
            conn.commit()
            cursor.close()
    except Exception as exc:
        logger.exception("Review %d failed", job_id)
        with get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("UPDATE review_jobs SET status = 'failed', error = %s WHERE id = %s", (str(exc)[:500], job_id))
            conn.commit()
            cursor.close()
    return True


async def review_loop(manager) -> None:
    while True:
        try:
            await asyncio.to_thread(run_next_review, manager)
        except Exception:
            logger.exception("Review worker failed")
        await asyncio.sleep(20)
