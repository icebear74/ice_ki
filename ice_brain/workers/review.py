"""Reanalyse recent user messages into reviewable memory proposals."""

import asyncio
import json
import logging
import re

from db.connection import get_connection
from db.memory import has_explicit_self_disclosure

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


def _validated_response(manager, prompt: str, valid, error: str):
    for attempt in range(2):
        try:
            result = _json_response(manager, prompt)
        except json.JSONDecodeError:
            result = None
        if valid(result):
            return result
        logger.warning("Review model response invalid (attempt %d): %s", attempt + 1, error)
    raise ValueError(error)


def _claim(available_models: tuple[str, ...]):
    if not available_models:
        return None
    with get_connection() as conn:
        cursor = conn.cursor()
        placeholders = ", ".join(["%s"] * len(available_models))
        cursor.execute(
            "SELECT id, user_id, cutoff, end_at, model_name FROM review_jobs "
            f"WHERE status = 'queued' AND model_name IN ({placeholders}) "
            "ORDER BY id LIMIT 1 FOR UPDATE",
            available_models,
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
            "SELECT 'user_memory', id, content, updated_at, category, temporal, expires_at FROM user_memory "
            "WHERE user_id = %s AND is_core = FALSE AND category != 'timezone' AND updated_at >= %s AND updated_at <= %s "
            "UNION ALL SELECT 'relation_memory', rm.id, rm.content, rm.updated_at, rm.category, rm.temporal, rm.expires_at "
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


def _proposals(manager, messages: list[str], memories: list[tuple], links: list[tuple] = (), warnings: list[str] | None = None) -> list[tuple]:
    if not messages:
        raise ValueError("Keine gespeicherten Nutzernachrichten im gewählten Zeitraum gefunden.")
    context = json.dumps(messages, ensure_ascii=False)
    if len(context) > MAX_TEXT * 2:
        raise ValueError("Die Gesprächsdaten sind für einen Durchlauf zu lang.")
    existing = json.dumps([
        {
            "content": row[2], "category": row[4], "temporal": row[5],
            "expires_at": str(row[6]) if len(row) > 6 and row[6] else None,
        }
        for row in memories
    ], ensure_ascii=False)
    if len(existing) > MAX_TEXT:
        raise ValueError("Die Erinnerungen sind für einen Durchlauf zu lang.")
    output = []
    for row in memories:
        source, memory_id, content, updated_at, category, temporal = row[:6]
        expires_at = row[6] if len(row) > 6 else None
        result = _validated_response(
            manager,
            "Prüfe diese gespeicherte Erinnerung ausschließlich anhand der Nutzernachrichten. "
            "Nur bei eindeutigen Belegen schlage delete oder replace vor; sonst keep. "
            "Niemals aus dem Kontext Tatsachen erfinden. "
            "Eine bloße Erwähnung eines Themas oder eine Frage wie 'Kennst du die PDC?' "
            "belegt nicht, dass der Benutzer das Thema mag, besitzt oder ausübt. "
            "Wenn eine Erinnerung nur so einer Frage zugeordnet ist, schlage delete vor. "
            "Gib nur JSON zurück: {\"action\":\"keep|delete|replace\","
            "\"proposed\":\"neuer vollständiger Fakt oder leer\","
            "\"category\":\"hobby|preference|experience oder leer\","
            "\"reason\":\"kurze Begründung\",\"evidence\":\"exaktes Zitat aus einer Nutzernachricht\"}. "
            "Prüfe auch Kategorie und zeitliche Einordnung: eine ausdrücklich gern ausgeübte Aktivität "
            "ist eine dauerhafte Vorliebe, selbst wenn die alte Erinnerung nur eine Frage oder current ist. "
            "Beispiel: 'ich fahre gerne Achterbahn' -> replace, 'Fährt gerne Achterbahn', hobby. "
            "Ein einmaliges Erlebnis kann als vergangene Tatsache dauerhaft aufgehoben werden: "
            "'Ich trinke gerade einen Espresso' -> replace, 'Hat Espresso getrunken', experience. "
            "Daraus darfst du weder eine Vorliebe noch eine Gewohnheit ableiten. "
            "Kategorie nur bei einem eindeutig belegten dauerhaften Fakt angeben; sonst leer lassen. "
            "Damit wird diese Erinnerung nach Bestätigung dauerhaft gespeichert. "
            f"\nErinnerung: {json.dumps(content, ensure_ascii=False)}"
            f"\nBisherige Kategorie: {category}; zeitlich: {temporal}."
            f"\nAblaufdatum: {expires_at or 'keines'}."
            f"\nWeitere Erinnerungen: {existing}\nNutzernachrichten: {context}",
            lambda value: isinstance(value, dict) and isinstance(value.get("action"), str)
            and value["action"] in {"keep", "delete", "replace"},
            "Das ausgewählte Modell hat eine ungültige Analyse geliefert.",
        )
        action = result["action"]
        if action == "keep":
            continue
        evidence = result.get("evidence", "")
        reason = result.get("reason", "")
        proposed = result.get("proposed", "")
        new_category = result.get("category")
        if new_category not in ("hobby", "preference", "experience") or source != "user_memory":
            new_category = None
        if not isinstance(evidence, str) or not evidence.strip() or len(evidence) > 1000 or not any(evidence in m for m in messages):
            continue
        if not isinstance(reason, str) or not reason.strip() or len(reason) > 500:
            continue
        if action == "replace" and (
            not isinstance(proposed, str) or not proposed.strip()
            or len(proposed) > 500
            or (proposed.strip() == content and (not new_category or (new_category == category and temporal == "permanent")))
        ):
            continue
        output.append((source, action, memory_id, None, content, proposed.strip() if action == "replace" else None,
                       new_category if action == "replace" else None, evidence, updated_at, reason.strip()))

    changed = {(row[0], row[2]) for row in output}
    for source, memory_id, content, updated_at, cache_id, title, summary in links:
        parent_source = "user_memory" if source == "memory_knowledge_link" else "relation_memory"
        if (parent_source, memory_id) in changed:
            continue
        article = f"{title}\n{summary[:500]}"
        prompt = (
            "Passt der Artikel als Hintergrundwissen zur Erinnerung? Im Zweifel keep. "
            'Antworte nur als JSON: {"action":"keep","reason":""} oder '
            '{"action":"unlink","reason":"Begründung"}. '
            f"\nErinnerung: {json.dumps(content, ensure_ascii=False)}"
            f"\nArtikel: {json.dumps(article, ensure_ascii=False)}"
        )
        result = None
        for attempt in range(2):
            try:
                result = _json_response(manager, prompt)
            except json.JSONDecodeError:
                result = None
            if isinstance(result, dict) and isinstance(result.get("action"), str) and result["action"] in {"keep", "unlink"}:
                break
            logger.warning("Review link %d/%d: invalid CPU response (attempt %d)", memory_id, cache_id, attempt + 1)
        else:
            if warnings is not None:
                warnings.append("Eine Recherche-Verknüpfung konnte nicht geprüft werden und bleibt unverändert.")
            continue
        reason = result.get("reason")
        if result["action"] == "unlink":
            if not isinstance(reason, str) or not reason.strip() or len(reason) > 500:
                logger.warning("Review link %d/%d: unlink has no valid reason", memory_id, cache_id)
                if warnings is not None:
                    warnings.append("Eine Recherche-Verknüpfung konnte nicht geprüft werden und bleibt unverändert.")
                continue
            output.append((source, "unlink", memory_id, cache_id, content, article,
                           None, article, updated_at, reason.strip()))

    for message in messages:
        if not has_explicit_self_disclosure(message):
            continue
        result = _validated_response(
            manager,
            "Extrahiere höchstens drei ausdrücklich vom Benutzer über sich selbst genannte neue Fakten. "
            "Beachte jeden Satz, auch Aussagen innerhalb einer Frage. "
            "Dauerhafte Vorlieben und Hobbys als hobby oder preference speichern. "
            "Eine einmalige Handlung darf als vergangenes Erlebnis in experience gespeichert werden: "
            "'Ich trinke gerade einen Espresso' ergibt 'Hat Espresso getrunken', nicht 'Trinkt gerne Espresso' "
            "und keine Behauptung über eine Gewohnheit oder die Gegenwart. "
            "Keine Fakten über andere Personen, keine Vermutungen. "
            "Eine nur aktuelle Erinnerung ersetzt kein dauerhaftes Erlebnis. "
            "Nicht erneut vorschlagen, was bereits dauerhaft gespeichert ist oder als Änderung vorgeschlagen wurde. "
            "Gib nur ein JSON-Array zurück, z.B. [{\"content\":\"Mag Tee\","
            "\"category\":\"preference\",\"evidence\":\"Ich mag Tee\"}]; "
            "wenn keine neuen Fakten vorhanden sind, gib [] aus. "
            f"\nBereits gespeicherte Fakten: {existing}"
            f"\nVorgeschlagene Änderungen: {json.dumps([row[5] for row in output if row[1] in {'add', 'replace'}], ensure_ascii=False)}"
            "\nNutzernachricht: " + json.dumps(message, ensure_ascii=False),
            lambda value: isinstance(value, list),
            "Das ausgewählte Modell hat eine ungültige Extraktion geliefert.",
        )
        for item in result[:3]:
            if not isinstance(item, dict):
                continue
            fact, category, evidence = item.get("content"), item.get("category"), item.get("evidence")
            if not isinstance(fact, str) or not fact.strip() or len(fact) > 500:
                continue
            if not isinstance(category, str) or category not in _CATEGORIES or not isinstance(evidence, str) or not evidence.strip() or len(evidence) > 1000:
                continue
            if evidence not in message:
                continue
            fact = fact.strip()
            if fact.casefold() in {row[2].casefold() for row in memories}:
                continue
            if any(row[1] in {"add", "replace"} and row[5].casefold() == fact.casefold() for row in output):
                continue
            output.append(("user_memory", "add", None, None, "", fact, category, evidence, None, "Neu aus dem Gespräch extrahiert"))
    from db.memory import _explicit_favorite_facts
    for message in messages:
        for fact, evidence in _explicit_favorite_facts(message):
            if len(fact) > 500 or len(evidence) > 1000:
                continue
            if fact.casefold() in {row[2].casefold() for row in memories}:
                continue
            if any(row[1] in {"add", "replace"} and row[5].casefold() == fact.casefold() for row in output):
                continue
            output.append(("user_memory", "add", None, None, "", fact, "preference", evidence, None,
                           "Ausdrücklich genannte Favoriten"))
    return output


def run_next_review(manager, main_manager=None) -> bool:
    available_models = []
    if manager is not main_manager and manager.is_ready("main"):
        available_models.append("cpu")
    if main_manager is not None and main_manager.is_ready("main"):
        available_models.append("main")
    job = _claim(tuple(available_models))
    if not job:
        return False
    job_id, user_id, cutoff, end_at, model_name = job
    selected_manager = main_manager if model_name == "main" else manager
    try:
        messages, memories, links = _load_inputs(user_id, cutoff, end_at)
        warnings = []
        candidates = _proposals(selected_manager, messages, memories, links, warnings)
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
                "UPDATE review_jobs SET status = 'completed', checked_count = %s, error = %s WHERE id = %s",
                (len(memories), f"{len(warnings)} Recherche-Verknüpfung(en) konnten nicht geprüft werden und bleiben unverändert." if warnings else None, job_id),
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


async def review_loop(manager, main_manager=None) -> None:
    while True:
        try:
            await asyncio.to_thread(run_next_review, manager, main_manager)
        except Exception:
            logger.exception("Review worker failed")
        await asyncio.sleep(20)
