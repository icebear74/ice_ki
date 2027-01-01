"""Reanalyse recent user messages into reviewable memory proposals."""

import asyncio
import difflib
import json
import logging
import re

from db.connection import get_connection
from db.memory import has_explicit_self_disclosure

logger = logging.getLogger(__name__)
MAX_MEMORIES = 80
MAX_MESSAGES = 100
MAX_TEXT = 12000
MAX_REBUILD_BATCH_MESSAGES = 20
MAX_LINKS = 100
_CATEGORIES = {
    "personal", "preference", "hobby", "relationship", "experience",
    "activity", "mood", "plan", "topic", "location",
}
_RELATION_CATEGORIES = _CATEGORIES - {"location"}
_RELATION_TYPES = {"partner", "friend", "family", "colleague", "acquaintance", "other"}
_TEMPORAL = {"permanent", "current", "past"}
_MAX_TTL_HOURS = 168


def _relation_evidence_is_grounded(messages: list[str], name: str, proposed: str, evidence: str) -> bool:
    """Conservatively resolve a numeric correction to the immediately preceding named statement."""
    numbers = r"\b\d+\b"
    proposed_numbers = re.findall(numbers, proposed)
    topics = set(re.findall(r"[^\W\d_]{4,}", proposed.casefold()))
    topics -= set(re.findall(r"[^\W\d_]+", name.casefold()))
    for index, message in enumerate(messages):
        if evidence not in message:
            continue
        if proposed_numbers and any(
            topics.intersection(re.findall(r"[^\W\d_]+", later.casefold()))
            and re.search(numbers, later)
            for later in messages[index + 1:]
        ):
            continue
        if name.casefold() in evidence.casefold():
            if proposed_numbers and proposed_numbers != re.findall(numbers, evidence)[:len(proposed_numbers)]:
                continue
            return True
        if index == 0 or not proposed_numbers:
            continue
        previous = messages[index - 1]
        named_statement = re.search(
            rf"\b{re.escape(name)}\s+hat\b", previous, re.IGNORECASE,
        )
        current_statement = re.search(
            r"\b(?:sie|meine\s+bekannte)\s+hat\b", message, re.IGNORECASE,
        )
        if not named_statement or not current_statement:
            continue
        other_context = previous[:named_statement.start()] + previous[named_statement.end():]
        if re.search(r"\b[A-ZÄÖÜ][a-zäöüß-]+\s+hat\b", other_context):
            continue
        previous_fact = previous[named_statement.end():].casefold()
        current_fact = message[current_statement.end():].casefold()
        if (
            not topics.intersection(re.findall(r"[^\W\d_]+", previous_fact))
            or not topics.intersection(re.findall(r"[^\W\d_]+", current_fact))
        ):
            continue
        if proposed_numbers != re.findall(numbers, current_fact)[:len(proposed_numbers)]:
            continue
        return True
    return False


def _directly_supported_memory(source: str, content: str, category: str, messages: list[str]) -> bool:
    if source == "user_memory" and category in {"location", "preference"}:
        from tools.geocoding import location_place_name
        place = location_place_name(content)
        if place:
            for message in messages:
                for sentence in re.split(r"[.!?\n]", message):
                    if re.search(r"\bich\s+(?:wohne|lebe)\s+in\b", sentence, re.IGNORECASE):
                        observed = location_place_name(sentence)
                        if observed and observed.casefold() == place.casefold():
                            return True
    if source == "relation_memory":
        match = re.match(r"\s*(.+?)\s+hat\b", content, re.IGNORECASE)
        if match:
            return any(
                _relation_evidence_is_grounded(messages, match.group(1), content, message)
                for message in messages
            )
    return False


def _is_third_party_evidence(evidence: str) -> bool:
    return bool(re.search(
        r"\b(?:meine?\s+(?:bekannte|freundin|freund|frau|mann|mutter|vater|"
        r"schwester|bruder|kollegin|kollege)|sie|er)\s+"
        r"(?:hat|ist|war|mag|liebt|wohnt|lebt)\b",
        evidence,
        re.IGNORECASE,
    ))


def _is_grounded_user_fact(fact: str, evidence: str) -> bool:
    """Require the cited quote itself to identify the user and support the fact."""
    first_person = re.compile(r"\b(?:ich|mich|mir|mein(?:e|en|em|er|es)?)\b", re.IGNORECASE)
    generic_terms = {
        "alt", "bin", "bruder", "brüder", "fahre", "fahrt", "fahren", "hat", "habe",
        "haben", "ist", "sind", "mag", "magst", "liebe", "liebt", "gerne", "sehr",
        "trinke", "trinkt", "trinken", "wohne", "wohnt", "wohnen", "besitze", "besitzt",
        "nutze", "nutzt", "spiele", "spielt", "spiele", "gerade", "grade", "heute",
        "morgen", "jahre", "jahr", "mit", "einen", "eine", "einer", "einem", "der",
        "die", "das", "den", "dem", "des", "und", "oder", "für", "von", "in",
        "meine", "meiner", "meinen", "mein", "gerade", "dauerhaft",
    }

    def tokens(text: str) -> set[str]:
        values = set(re.findall(r"[^\W_]+", text.casefold()))
        return {value[:-2] if len(value) > 6 and value.endswith("en") else value for value in values}

    for sentence in re.split(r"(?<=[.!?])\s+|\n+", evidence):
        if not first_person.search(sentence):
            continue
        evidence_tokens = tokens(sentence)
        fact_tokens = tokens(fact)
        meaningful = fact_tokens - generic_terms
        if not meaningful.intersection(evidence_tokens):
            continue
        numbers = set(re.findall(r"\b\d+\b", fact))
        if not numbers.issubset(set(re.findall(r"\b\d+\b", sentence))):
            continue
        return True
    return False


def _matches_existing_fact(fact: str, category: str, memories: list[tuple], output: list[tuple]) -> bool:
    if category == "location":
        from tools.geocoding import location_place_name
        place = location_place_name(fact)
        if place:
            for row in memories:
                if row[0] == "user_memory" and row[4] in {"location", "preference"}:
                    old_place = location_place_name(row[2])
                    if old_place and old_place.casefold() == place.casefold():
                        return True

    def normalized(value: str) -> str:
        return " ".join(re.findall(r"[^\W_]+", value.casefold(), re.UNICODE))

    current = normalized(fact)
    if not current:
        return False
    for row in memories:
        if row[0] == "user_memory" and row[4] == category:
            previous = normalized(row[2])
            if previous and (current in previous or previous in current):
                return True
            if category != "location" and difflib.SequenceMatcher(None, current, previous).ratio() >= 0.9:
                return True
    return any(
        row[1] in {"add", "replace"}
        and row[6] == category
        and normalized(row[5] or "") == current
        for row in output
    )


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
            "SELECT id, user_id, cutoff, end_at, model_name, review_type, show_progress FROM review_jobs "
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
            "WHERE user_id = %s AND is_core = FALSE AND category != 'timezone' AND created_at <= %s "
            "UNION ALL SELECT 'relation_memory', rm.id, rm.content, rm.updated_at, rm.category, rm.temporal, rm.expires_at "
            "FROM relation_memory rm JOIN relations r ON r.id = rm.relation_id "
            "WHERE r.user_id = %s AND rm.created_at <= %s ORDER BY 1, 2 LIMIT %s",
            (user_id, end_at, user_id, end_at, MAX_MEMORIES + 1),
        )
        memories = cursor.fetchall()
        cursor.execute(
            "SELECT 'memory_knowledge_link', m.id, m.content, m.updated_at, w.id, w.title, w.summary "
            "FROM memory_knowledge_link l JOIN user_memory m ON m.id = l.memory_id "
            "JOIN wiki_cache w ON w.id = l.cache_id "
            "WHERE m.user_id = %s AND m.is_core = FALSE AND m.category != 'timezone' AND m.created_at <= %s "
            "UNION ALL SELECT 'relation_knowledge_link', rm.id, rm.content, rm.updated_at, w.id, w.title, w.summary "
            "FROM relation_knowledge_link l JOIN relation_memory rm ON rm.id = l.memory_id "
            "JOIN relations r ON r.id = rm.relation_id JOIN wiki_cache w ON w.id = l.cache_id "
            "WHERE r.user_id = %s AND rm.created_at <= %s ORDER BY 1, 2, 5 LIMIT %s",
            (user_id, end_at, user_id, end_at, MAX_LINKS + 1),
        )
        links = cursor.fetchall()
        cursor.close()
    if len(memories) > MAX_MEMORIES or len(links) > MAX_LINKS:
        raise ValueError("Zu viele Erinnerungen oder Wiki-Verknüpfungen für einen Durchlauf. Bitte die manuelle Verwaltung verwenden.")
    if len(messages) > MAX_MESSAGES or sum(map(len, messages)) > MAX_TEXT:
        raise ValueError("Zu viele Daten für einen Durchlauf. Bitte einen kürzeren Zeitraum wählen.")
    return messages, memories, links


def _load_rebuild_inputs(user_id: str, end_at):
    with get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute(
            "SELECT content FROM conversation_log WHERE user_id = %s AND role = 'user' "
            "AND created_at <= %s ORDER BY created_at, id",
            (user_id, end_at),
        )
        messages = [row[0] for row in cursor.fetchall()]
        cursor.execute(
            "SELECT 'user_memory', id, content, updated_at, category, temporal, expires_at FROM user_memory "
            "WHERE user_id = %s AND is_core = FALSE AND category != 'timezone' AND created_at <= %s "
            "UNION ALL SELECT 'relation_memory', rm.id, rm.content, rm.updated_at, rm.category, rm.temporal, rm.expires_at "
            "FROM relation_memory rm JOIN relations r ON r.id = rm.relation_id "
            "WHERE r.user_id = %s AND rm.created_at <= %s ORDER BY 1, 2",
            (user_id, end_at, user_id, end_at),
        )
        memories = cursor.fetchall()
        cursor.close()
    if not messages:
        raise ValueError("Keine gespeicherten Nutzernachrichten für den Gedächtnis-Neuaufbau gefunden.")
    return messages, memories


def _rebuild_batches(messages: list[str]):
    batch = []
    length = 0
    for message in messages:
        if len(message) > MAX_TEXT:
            raise ValueError("Eine gespeicherte Nachricht ist zu lang für die sichere Analyse.")
        if batch and (
            len(batch) >= MAX_REBUILD_BATCH_MESSAGES
            or length + len(message) > MAX_TEXT
        ):
            yield batch
            batch, length = [], 0
        batch.append(message)
        length += len(message)
    if batch:
        yield batch


def _proposals(
    manager,
    messages: list[str],
    memories: list[tuple],
    links: list[tuple] = (),
    warnings: list[str] | None = None,
    extract_only: bool = False,
) -> list[tuple]:
    if not messages:
        raise ValueError("Keine gespeicherten Nutzernachrichten im gewählten Zeitraum gefunden.")
    context = json.dumps(messages, ensure_ascii=False)
    if len(context) > MAX_TEXT * 2:
        raise ValueError("Die Gesprächsdaten sind für einen Durchlauf zu lang.")
    existing_rows = memories[:MAX_MEMORIES] if extract_only else memories
    existing = json.dumps([
        {
            "content": row[2], "category": row[4], "temporal": row[5],
            "expires_at": str(row[6]) if len(row) > 6 and row[6] else None,
        }
        for row in existing_rows
    ], ensure_ascii=False)
    if len(existing) > MAX_TEXT:
        raise ValueError("Die Erinnerungen sind für einen Durchlauf zu lang.")
    output = []
    for row in (() if extract_only else memories):
        source, memory_id, content, updated_at, category, temporal = row[:6]
        expires_at = row[6] if len(row) > 6 else None
        result = _validated_response(
            manager,
            "Prüfe diese gespeicherte Erinnerung ausschließlich anhand der Nutzernachrichten. "
            "Nur bei eindeutigen Belegen schlage replace oder move_to_relation vor; sonst keep. "
            "Niemals aus dem Kontext Tatsachen erfinden. "
            "Ein fehlender Beleg im untersuchten Zeitraum ist kein Beweis, dass eine Erinnerung falsch ist. "
            "Explizite Selbstaussagen wie 'Ich wohne in X' belegen den eigenen Wohnort. "
            "Mögliche unbelegte oder doppelte Einträge kannst du als delete zur manuellen Prüfung markieren; "
            "sie werden nicht automatisch gelöscht. Erkläre dabei, dass der Beleg fehlt oder dass es sich nur um ein mögliches Duplikat handelt. "
            "Eine direkte Korrektur wie 'ich habe mich vertan, meine Bekannte hat 4 Brüder' bezieht sich "
            "bei eindeutigem Gesprächsbezug auf die zuvor genannte Bekannte; die neuere Angabe ersetzt die ältere. "
            "Auch 'sie hat sogar 4 Brüder' nach 'Anna Beispiel hat 3 Brüder' kann diese Korrektur sein. "
            "Verwende stets die letzte eindeutige Korrektur, erhalte den korrigierten Beziehungsfakt. "
            "Ist der Bezug nicht eindeutig, lösche den Beziehungsfakt nicht, sondern lasse ihn unverändert. "
            "Wenn die Erinnerung eine eindeutig benannte andere Person beschreibt und fälschlich in user_memory liegt, "
            "schlage move_to_relation vor und liefere deren Namen, relation_type und einen Fakt mit Namen. "
            "Familienangaben wie die Anzahl von Geschwistern einer anderen Person gehören in relation_memory, nie in user_memory. "
            "Ein ausdrücklich genannter Wohnort gehört in location. "
            "'Das ist in der Nähe von X' kann eine Orts-Erläuterung zur Unterscheidung gleichnamiger Orte sein; "
            "es ist weder ein Wohnort X noch ein eigener persönlicher Fakt. "
            "Ein solcher isolierter Nähe-Eintrag ist lediglich zur manuellen Prüfung zu markieren; "
            "der ausdrücklich genannte Wohnort selbst bleibt erhalten. "
            "Bei einer Wohnortkorrektur keine Koordinaten erfinden oder vom falschen Bezugsort übernehmen. "
            "Eine bloße Erwähnung eines Themas oder eine Frage wie 'Kennst du die PDC?' "
            "belegt nicht, dass der Benutzer das Thema mag, besitzt oder ausübt. "
            "Wenn eine Erinnerung nur so einer Frage zugeordnet ist, schlage delete vor. "
            "Gib nur JSON zurück: {\"action\":\"keep|delete|replace|move_to_relation\","
            "\"proposed\":\"neuer vollständiger Fakt oder leer\","
            "\"category\":\"Kategorie oder leer\","
            "\"temporal\":\"permanent|current|past\","
            "\"ttl_hours\":8,"
            "\"relation_name\":\"Name oder leer\","
            "\"relation_type\":\"partner|friend|family|colleague|acquaintance|other oder leer\","
            "\"reason\":\"kurze Begründung\",\"evidence\":\"exaktes Zitat aus einer Nutzernachricht\"}. "
            "Prüfe Kategorie UND Zeit: Eine gerade laufende Handlung ist activity/current. "
            "Beim Espresso als Getränk gilt ttl_hours=1 als kurze, vorsichtige Erinnerungsfrist; "
            "z.B. 'Ich trinke gerade Espresso' -> 'Trinkt gerade Espresso'. "
            "Eine ausdrücklich allgemeine, dauerhafte Gewohnheit/Vorliebe wie 'Ich trinke Espresso' ist preference/permanent. "
            "Leite aus einem einmaligen Ereignis keine Gewohnheit ab. Hobbys und ausdrücklich gern ausgeübte Aktivitäten "
            "sind permanent. Bei permanent oder past ist ttl_hours null; bei current ttl_hours muss 1 bis 168 sein. "
            "Setze ttl_hours niemals, wenn die Nachricht keine begrenzte aktuelle Handlung belegt. "
            "Nur bei einem eindeutig belegten Fakt ändern; sonst keep. "
            f"\nErinnerung: {json.dumps(content, ensure_ascii=False)}"
            f"\nBisherige Kategorie: {category}; zeitlich: {temporal}."
            f"\nAblaufdatum: {expires_at or 'keines'}."
            f"\nWeitere Erinnerungen: {existing}\nNutzernachrichten: {context}",
            lambda value: isinstance(value, dict) and isinstance(value.get("action"), str)
            and value["action"] in {"keep", "delete", "replace", "move_to_relation"},
            "Das ausgewählte Modell hat eine ungültige Analyse geliefert.",
        )
        action = result["action"]
        if action == "keep":
            continue
        if action == "delete":
            if _directly_supported_memory(source, content, category, messages):
                if warnings is not None:
                    warnings.append(f"Erinnerung {source}/{memory_id}: Löschhinweis verworfen, da die Aussage im Gespräch gestützt wird.")
                continue
            reason = result.get("reason")
            evidence = result.get("evidence")
            if not isinstance(reason, str) or not reason.strip() or len(reason) > 500:
                reason = "Das Modell empfiehlt eine manuelle Prüfung."
            if not isinstance(evidence, str) or not evidence.strip() or len(evidence) > 1000 or not any(evidence in m for m in messages):
                evidence = "Kein passendes Gesprächszitat im gewählten Zeitraum."
            output.append((source, action, memory_id, None, content, None, None, evidence,
                           updated_at, reason.strip(), None, None, None, None))
            continue
        if warnings is not None:
            warnings.append(f"Erinnerung {source}/{memory_id}: Änderungsvorschlag ungültig oder ohne passenden Gesprächsbeleg; unverändert.")
        evidence = result.get("evidence", "")
        reason = result.get("reason", "")
        proposed = result.get("proposed", "")
        new_category = result.get("category")
        if new_category not in _CATEGORIES:
            new_category = None
        temporal = result.get("temporal")
        ttl_hours = result.get("ttl_hours")
        if temporal not in _TEMPORAL:
            continue
        if temporal == "current":
            if not isinstance(ttl_hours, int) or isinstance(ttl_hours, bool) or not 1 <= ttl_hours <= _MAX_TTL_HOURS:
                continue
        elif ttl_hours is not None:
            continue
        relation_name = result.get("relation_name")
        relation_type = result.get("relation_type")
        if action == "move_to_relation":
            if (
                source != "user_memory"
                or not isinstance(relation_name, str)
                or not relation_name.strip()
                or len(relation_name) > 128
                or relation_type not in _RELATION_TYPES
                or new_category not in _RELATION_CATEGORIES
                or not isinstance(proposed, str)
                or not isinstance(evidence, str)
                or not _relation_evidence_is_grounded(messages, relation_name.strip(), proposed, evidence)
            ):
                continue
            relation_name = relation_name.strip()
        else:
            relation_name = None
            relation_type = None
        if not isinstance(evidence, str) or not evidence.strip() or len(evidence) > 1000 or not any(evidence in m for m in messages):
            continue
        if not isinstance(reason, str) or not reason.strip() or len(reason) > 500:
            continue
        if action in {"replace", "move_to_relation"} and (
            not isinstance(proposed, str) or not proposed.strip()
            or len(proposed) > 500
            or (action == "replace" and proposed.strip() == content and not new_category and temporal == row[5])
        ):
            continue
        output.append((source, action, memory_id, None, content,
                       proposed.strip() if action in {"replace", "move_to_relation"} else None,
                       new_category if action in {"replace", "move_to_relation"} else None, evidence,
                       updated_at, reason.strip(), temporal, ttl_hours, relation_name, relation_type))
        if warnings is not None:
            warnings.pop()

    changed = {(row[0], row[2]) for row in output}
    for source, memory_id, content, updated_at, cache_id, title, summary in (() if extract_only else links):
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
                           None, article, updated_at, reason.strip(), None, None, None, None))

    for message in messages:
        if not has_explicit_self_disclosure(message):
            continue
        result = _validated_response(
            manager,
            "Extrahiere bis zu sechs ausdrücklich vom Benutzer über sich selbst genannte neue Fakten. "
            "Beachte jeden Satz, auch Aussagen innerhalb einer Frage. "
            "Dauerhafte Vorlieben und Hobbys als hobby oder preference speichern. "
            "Eine gerade laufende Handlung als activity/current speichern. "
            "Espresso trinken ist mit ttl_hours=1 eine kurze, vorübergehende Aktivität, "
            "'Ich trinke gerade einen Espresso' ergibt 'Trinkt gerade Espresso'. "
            "Eine ausdrücklich allgemeine Gewohnheit wie 'Ich trinke Espresso' ist preference/permanent. "
            "Keine Fakten über andere Personen, keine Vermutungen. "
            "Nicht erneut vorschlagen, was bereits dauerhaft gespeichert ist oder als Änderung vorgeschlagen wurde. "
            "Frage den Assistenten betreffende Fragen wie 'magst du das auch?' belegen keine Vorliebe des Benutzers. "
            "Beispiel mit mehreren Fakten: 'Ich fahre gerne Achterbahn, meine Lieblingsbahnen sind Taron und Voltron, "
            "ich trinke gerade Espresso – magst du den auch? – und ich wohne in Dinslaken nahe Duisburg.' "
            "Extrahiere Hobby, beide Favoriten, Espresso als activity/current mit ttl_hours=1 und Wohnort Dinslaken. "
            "Duisburg ist hier nur Ortskontext, keine weitere Erinnerung. "
            "Gib nur ein JSON-Array mit Beleg pro Fakt zurück, z.B. [{\"content\":\"Fährt gerne Achterbahn\","
            "\"category\":\"hobby\",\"temporal\":\"permanent\",\"ttl_hours\":null,"
            "\"evidence\":\"Ich fahre gerne Achterbahn\"},"
            "{\"content\":\"Trinkt gerade Espresso\",\"category\":\"activity\",\"temporal\":\"current\","
            "\"ttl_hours\":1,\"evidence\":\"ich trinke gerade Espresso\"}]; "
            "bei mehreren Fakten muss jeder einzeln und mit seinem genauen Beleg enthalten sein. "
            "Wenn keine neuen Fakten vorhanden sind, gib [] aus. "
            f"\nBereits gespeicherte Fakten: {existing}"
            f"\nVorgeschlagene Änderungen: {json.dumps([row[5] for row in output if row[1] in {'add', 'replace'}], ensure_ascii=False)}"
            "\nNutzernachricht: " + json.dumps(message, ensure_ascii=False),
            lambda value: isinstance(value, list),
            "Das ausgewählte Modell hat eine ungültige Extraktion geliefert.",
        )
        for item in result[:6]:
            if not isinstance(item, dict):
                if warnings is not None:
                    warnings.append("Ein vorgeschlagener neuer Fakt hat ein ungültiges Format und wurde nicht übernommen.")
                continue
            fact, category, evidence = item.get("content"), item.get("category"), item.get("evidence")
            if not isinstance(fact, str) or not fact.strip() or len(fact) > 500:
                if warnings is not None:
                    warnings.append("Ein vorgeschlagener neuer Fakt enthält keinen gültigen Inhalt.")
                continue
            temporal = item.get("temporal")
            ttl_hours = item.get("ttl_hours")
            if not isinstance(category, str) or category not in _CATEGORIES or temporal not in _TEMPORAL or not isinstance(evidence, str) or not evidence.strip() or len(evidence) > 1000:
                if warnings is not None:
                    warnings.append("Ein vorgeschlagener neuer Fakt enthält ungültige Metadaten oder keinen Gesprächsbeleg.")
                continue
            if temporal == "current":
                if not isinstance(ttl_hours, int) or isinstance(ttl_hours, bool) or not 1 <= ttl_hours <= _MAX_TTL_HOURS:
                    if warnings is not None:
                        warnings.append("Ein aktueller neuer Fakt enthält keine gültige Ablaufzeit.")
                    continue
            elif ttl_hours is not None:
                if warnings is not None:
                    warnings.append("Ein dauerhafter neuer Fakt enthält eine ungültige Ablaufzeit.")
                continue
            if evidence not in message:
                if warnings is not None:
                    warnings.append("Ein vorgeschlagener neuer Fakt ist nicht durch ein Gesprächszitat belegt.")
                continue
            if not _is_grounded_user_fact(fact, evidence):
                if warnings is not None:
                    warnings.append("Ein neuer persönlicher Fakt wurde verworfen, weil sein Beleg keine passende Selbstaussage enthält.")
                continue
            fact = fact.strip()
            if _is_third_party_evidence(evidence):
                if warnings is not None:
                    warnings.append("Eine Drittpersonen-Aussage wurde nicht als persönliche Erinnerung übernommen.")
                continue
            if _matches_existing_fact(fact, category, memories, output):
                continue
            output.append(("user_memory", "add", None, None, "", fact, category, evidence, None,
                           "Neu aus dem Gespräch extrahiert", temporal, ttl_hours, None, None))
    from db.memory import (
        _explicit_coaster_hobby_facts,
        _explicit_current_drink_facts,
        _explicit_favorite_facts,
    )
    for message in messages:
        for fact, evidence in _explicit_coaster_hobby_facts(message):
            if not _matches_existing_fact(fact, "hobby", memories, output):
                output.append(("user_memory", "add", None, None, "", fact, "hobby", evidence, None,
                               "Ausdrücklich genanntes Hobby", "permanent", None, None, None))
        for fact, evidence in _explicit_current_drink_facts(message):
            if not _matches_existing_fact(fact, "activity", memories, output):
                output.append(("user_memory", "add", None, None, "", fact, "activity", evidence, None,
                               "Ausdrücklich genannte aktuelle Handlung", "current", 1, None, None))
        for fact, evidence in _explicit_favorite_facts(message):
            if len(fact) > 500 or len(evidence) > 1000:
                continue
            if _matches_existing_fact(fact, "preference", memories, output):
                continue
            output.append(("user_memory", "add", None, None, "", fact, "preference", evidence, None,
                           "Ausdrücklich genannte Favoriten", "permanent", None, None, None))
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
    job_id, user_id, cutoff, end_at, model_name, review_type, show_progress = job
    selected_manager = main_manager if model_name == "main" else manager
    try:
        warnings = []
        if review_type == "rebuild":
            messages, memories = _load_rebuild_inputs(user_id, end_at)
            candidates = []
            known_candidates = []
            existing_user_memories = [row for row in memories if row[0] == "user_memory"]
            if show_progress:
                with get_connection() as conn:
                    cursor = conn.cursor()
                    cursor.execute(
                        "UPDATE review_jobs SET total_count = %s, checked_count = 0 WHERE id = %s",
                        (len(messages), job_id),
                    )
                    conn.commit()
                    cursor.close()
            processed = 0
            for batch in _rebuild_batches(messages):
                proposed = _proposals(
                    selected_manager, batch, existing_user_memories,
                    warnings=warnings, extract_only=True,
                )
                for candidate in proposed:
                    known_memory_rows = existing_user_memories + [
                        ("user_memory", None, item[5], None, item[6], item[10])
                        for item in known_candidates
                    ]
                    if _matches_existing_fact(
                        candidate[5], candidate[6], known_memory_rows, known_candidates,
                    ):
                        continue
                    candidates.append(candidate)
                    known_candidates.append(candidate)
                processed += len(batch)
                if show_progress:
                    with get_connection() as conn:
                        cursor = conn.cursor()
                        cursor.execute(
                            "UPDATE review_jobs SET checked_count = %s WHERE id = %s",
                            (processed, job_id),
                        )
                        conn.commit()
                        cursor.close()
            checked_count = len(messages)
            review_version = 3
        else:
            messages, memories, links = _load_inputs(user_id, cutoff, end_at)
            candidates = _proposals(selected_manager, messages, memories, links, warnings)
            checked_count = len(memories)
            review_version = 2
        with get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("DELETE FROM review_candidates WHERE job_id = %s", (job_id,))
            for candidate in candidates:
                cursor.execute(
                    "INSERT INTO review_candidates "
                    "(job_id, source, action, memory_id, cache_id, content, proposed_content, category, evidence, "
                    "memory_updated_at, reason, temporal, ttl_hours, relation_name, relation_type) "
                    "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)",
                    (job_id, *candidate),
                )
            cursor.execute(
                "UPDATE review_jobs SET status = 'completed', review_version = %s, checked_count = %s, error = %s WHERE id = %s",
                (review_version, checked_count, "\n".join(warnings)[:500] if warnings else None, job_id),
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
