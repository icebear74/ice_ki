"""User-scoped review jobs and explicitly confirmed deletions."""

from db.connection import get_connection


def create_review(user_id: str, days: int, model_name: str = "cpu") -> int:
    if not 1 <= days <= 30:
        raise ValueError("Der Zeitraum muss zwischen 1 und 30 Tagen liegen.")
    if model_name not in {"cpu", "main"}:
        raise ValueError("Unbekanntes Modell für die Neuanalyse.")
    with get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute(
            "INSERT INTO review_jobs (user_id, days, model_name, cutoff, end_at) "
            "VALUES (%s, %s, %s, DATE_SUB(NOW(), INTERVAL %s DAY), NOW())",
            (user_id, days, model_name, days),
        )
        result = cursor.lastrowid
        conn.commit()
        cursor.close()
    return result


def create_memory_rebuild(user_id: str, model_name: str = "cpu", show_progress: bool = False) -> int:
    if model_name not in {"cpu", "main"}:
        raise ValueError("Unbekanntes Modell für den Gedächtnis-Neuaufbau.")
    with get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute(
            "INSERT INTO review_jobs (user_id, days, model_name, review_type, show_progress, cutoff, end_at) "
            "VALUES (%s, 0, %s, 'rebuild', %s, '1970-01-01 00:00:00', NOW())",
            (user_id, model_name, show_progress),
        )
        result = cursor.lastrowid
        conn.commit()
        cursor.close()
    return result


def get_review(user_id: str, job_id: int | None = None) -> tuple | None:
    with get_connection() as conn:
        cursor = conn.cursor()
        query = (
            "SELECT id, days, status, checked_count, error, model_name, review_version, review_type, "
            "show_progress, total_count FROM review_jobs "
            "WHERE user_id = %s "
        )
        params = (user_id,)
        if job_id is not None:
            query += "AND id = %s "
            params = (user_id, job_id)
        cursor.execute(query + "ORDER BY id DESC LIMIT 1", params)
        job = cursor.fetchone()
        if not job:
            cursor.close()
            return None
        cursor.execute(
            "SELECT action, source, memory_id, content, proposed_content, reason, evidence, category, "
            "temporal, ttl_hours, relation_name, relation_type, id "
            "FROM review_candidates WHERE job_id = %s ORDER BY id",
            (job[0],),
        )
        candidates = cursor.fetchall()
        cursor.close()
    return (*job, candidates)


def discard_review_candidate(user_id: str, job_id: int, candidate_id: int) -> bool:
    """Dismiss one proposal without changing any stored memory."""
    with get_connection() as conn:
        cursor = conn.cursor()
        try:
            cursor.execute(
                "SELECT status, review_version FROM review_jobs WHERE id = %s AND user_id = %s FOR UPDATE",
                (job_id, user_id),
            )
            job = cursor.fetchone()
            if not job or job[0] != "completed" or job[1] not in {2, 3}:
                raise ValueError("Diese Vorschau ist nicht mehr bearbeitbar. Bitte erneut analysieren.")
            cursor.execute(
                "DELETE c FROM review_candidates c JOIN review_jobs j ON j.id = c.job_id "
                "WHERE c.job_id = %s AND c.id = %s AND j.user_id = %s",
                (job_id, candidate_id, user_id),
            )
            removed = cursor.rowcount == 1
            conn.commit()
            return removed
        except Exception:
            conn.rollback()
            raise
        finally:
            cursor.close()


def apply_review(user_id: str, job_id: int, candidate_id: int | None = None) -> int:
    """Apply one explicitly selected, unchanged, user-owned candidate."""
    if candidate_id is None or candidate_id <= 0:
        raise ValueError("Bitte einen einzelnen Vorschlag mit Analyse-ID und Vorschlag-ID auswählen.")
    user_categories = {
        "personal", "preference", "hobby", "relationship", "experience",
        "activity", "mood", "plan", "topic", "location",
    }
    relation_categories = user_categories - {"location"}
    relation_types = {"partner", "friend", "family", "colleague", "acquaintance", "other"}
    locations_to_geocode = []

    with get_connection() as conn:
        cursor = conn.cursor()
        try:
            cursor.execute(
                "SELECT status, review_version FROM review_jobs WHERE id = %s AND user_id = %s FOR UPDATE",
                (job_id, user_id),
            )
            row = cursor.fetchone()
            if not row or row[0] != "completed":
                raise ValueError("Die abgeschlossene Vorschau wurde nicht gefunden oder bereits angewendet.")
            if row[1] not in {2, 3}:
                raise ValueError("Diese alte Vorschau ist nicht mehr anwendbar. Bitte erneut analysieren.")
            cursor.execute(
                "SELECT action, source, memory_id, cache_id, content, memory_updated_at, proposed_content, "
                "category, temporal, ttl_hours, relation_name, relation_type "
                "FROM review_candidates WHERE job_id = %s AND id = %s",
                (job_id, candidate_id),
            )
            candidates = cursor.fetchall()
            if not candidates:
                raise ValueError("Der Vorschlag wurde nicht gefunden oder bereits angewendet.")
            if candidates[0][0] == "delete":
                raise ValueError("Löschvorschläge dienen nur zur Prüfung. Bitte gegebenenfalls in Erinnerungen / Wiki manuell löschen.")
            for (action, source, memory_id, cache_id, content, updated_at, proposed, category,
                 temporal, ttl_hours, relation_name, relation_type) in candidates:
                if action not in {"add", "replace", "unlink", "move_to_relation"}:
                    raise ValueError("Die Vorschau enthält eine unbekannte Aktion.")
                if action == "unlink":
                    if source == "memory_knowledge_link":
                        cursor.execute(
                            "SELECT m.content, m.updated_at, w.title, w.summary FROM memory_knowledge_link l "
                            "JOIN user_memory m ON m.id = l.memory_id JOIN wiki_cache w ON w.id = l.cache_id "
                            "WHERE m.user_id = %s AND m.is_core = FALSE AND m.category != 'timezone' AND m.id = %s AND w.id = %s FOR UPDATE",
                            (user_id, memory_id, cache_id),
                        )
                    elif source == "relation_knowledge_link":
                        cursor.execute(
                            "SELECT rm.content, rm.updated_at, w.title, w.summary FROM relation_knowledge_link l "
                            "JOIN relation_memory rm ON rm.id = l.memory_id JOIN relations r ON r.id = rm.relation_id "
                            "JOIN wiki_cache w ON w.id = l.cache_id "
                            "WHERE r.user_id = %s AND rm.id = %s AND w.id = %s FOR UPDATE",
                            (user_id, memory_id, cache_id),
                        )
                    else:
                        raise ValueError("Die Vorschau enthält eine unbekannte Verknüpfung.")
                    link = cursor.fetchone()
                    if not link or link[0] != content or link[1] != updated_at or f"{link[2]}\n{link[3][:500]}" != proposed:
                        raise ValueError("Eine Recherche-Verknüpfung wurde inzwischen geändert oder gelöscht. Bitte erneut analysieren.")
                    continue
                if action == "add":
                    allowed_categories = user_categories if source == "user_memory" else relation_categories
                    if (
                        source not in {"user_memory", "relation_memory"}
                        or category not in allowed_categories
                        or not proposed
                        or temporal not in {"permanent", "current", "past"}
                        or (temporal == "current" and (ttl_hours is None or not 1 <= ttl_hours <= 168))
                        or (temporal != "current" and ttl_hours is not None)
                    ):
                        raise ValueError("Die Vorschau enthält einen ungültigen neuen Fakt.")
                    if source == "user_memory":
                        from db.memory import _find_similar
                        if _find_similar(cursor, user_id, category, proposed) is not None:
                            raise ValueError("Ein vorgeschlagener neuer Fakt existiert bereits. Bitte erneut analysieren.")
                    elif not relation_name or len(relation_name) > 128 or relation_type not in relation_types:
                        raise ValueError("Die Vorschau enthält eine ungültige Beziehung.")
                    continue
                if action == "move_to_relation" and (
                    source != "user_memory"
                    or not proposed
                    or not relation_name
                    or len(relation_name) > 128
                    or relation_type not in relation_types
                    or category not in relation_categories
                    or temporal not in {"permanent", "current", "past"}
                    or (temporal == "current" and (ttl_hours is None or not 1 <= ttl_hours <= 168))
                    or (temporal != "current" and ttl_hours is not None)
                ):
                    raise ValueError("Die Vorschau enthält eine ungültige Beziehungszuordnung.")
                if action == "replace" and (
                    not proposed
                    or category not in (user_categories if source == "user_memory" else relation_categories)
                    or temporal not in {"permanent", "current", "past"}
                    or (temporal == "current" and (ttl_hours is None or not 1 <= ttl_hours <= 168))
                    or (temporal != "current" and ttl_hours is not None)
                ):
                    raise ValueError("Die Vorschau enthält eine ungültige Änderung.")
                if source == "user_memory":
                    cursor.execute(
                        "SELECT content, updated_at FROM user_memory WHERE id = %s AND user_id = %s "
                        "AND is_core = FALSE AND category != 'timezone' FOR UPDATE",
                        (memory_id, user_id),
                    )
                elif source == "relation_memory":
                    cursor.execute(
                        "SELECT rm.content, rm.updated_at FROM relation_memory rm "
                        "JOIN relations r ON r.id = rm.relation_id "
                        "WHERE rm.id = %s AND r.user_id = %s FOR UPDATE",
                        (memory_id, user_id),
                    )
                else:
                    raise ValueError("Die Vorschau enthält eine unbekannte Datenart.")
                current = cursor.fetchone()
                if not current or current[0] != content or current[1] != updated_at:
                    raise ValueError("Eine Erinnerung wurde inzwischen geändert oder gelöscht. Bitte erneut analysieren.")

            for (action, source, memory_id, cache_id, _, _, proposed, category,
                 temporal, ttl_hours, relation_name, relation_type) in candidates:
                if action == "unlink":
                    table = "memory_knowledge_link" if source == "memory_knowledge_link" else "relation_knowledge_link"
                    cursor.execute(f"DELETE FROM {table} WHERE memory_id = %s AND cache_id = %s", (memory_id, cache_id))
                elif action in {"add", "move_to_relation"}:
                    if action == "move_to_relation":
                        cursor.execute(
                            "SELECT id FROM relations WHERE user_id = %s AND LOWER(name) = LOWER(%s) "
                            "ORDER BY id LIMIT 1 FOR UPDATE",
                            (user_id, relation_name),
                        )
                        relation = cursor.fetchone()
                        if relation:
                            relation_id = relation[0]
                        else:
                            cursor.execute(
                                "INSERT INTO relations (user_id, name, relation_type, confirmed) "
                                "VALUES (%s, %s, %s, FALSE)",
                                (user_id, relation_name, relation_type),
                            )
                            relation_id = cursor.lastrowid
                    elif source == "relation_memory":
                        cursor.execute(
                            "SELECT id FROM relations WHERE user_id = %s AND LOWER(name) = LOWER(%s) "
                            "ORDER BY id LIMIT 1 FOR UPDATE",
                            (user_id, relation_name),
                        )
                        relation = cursor.fetchone()
                        if relation:
                            relation_id = relation[0]
                        else:
                            cursor.execute(
                                "INSERT INTO relations (user_id, name, relation_type, confirmed) "
                                "VALUES (%s, %s, %s, FALSE)",
                                (user_id, relation_name, relation_type),
                            )
                            relation_id = cursor.lastrowid
                    vector = None
                    if proposed:
                        from tools.embeddings import embed_one, vec_to_text
                        vector = vec_to_text(embed_one(proposed))
                    expires_expression = "IF(%s IS NULL, NULL, DATE_ADD(NOW(), INTERVAL %s HOUR))"
                    if action == "add" and source == "user_memory":
                        cursor.execute(
                            "INSERT INTO user_memory "
                            "(user_id, category, content, importance, temporal, expires_at, embedding) "
                            f"VALUES (%s, %s, %s, 0.6, %s, {expires_expression}, VEC_FromText(%s))",
                            (user_id, category, proposed, temporal, ttl_hours, ttl_hours, vector),
                        )
                        if category == "location":
                            locations_to_geocode.append((cursor.lastrowid, proposed))
                    elif source == "relation_memory":
                        cursor.execute(
                            "INSERT INTO relation_memory "
                            "(relation_id, category, content, importance, temporal, expires_at, embedding) "
                            f"VALUES (%s, %s, %s, 0.6, %s, {expires_expression}, VEC_FromText(%s))",
                            (relation_id, category, proposed, temporal, ttl_hours, ttl_hours, vector),
                        )
                    else:
                        cursor.execute(
                            "SELECT id FROM relation_memory WHERE relation_id = %s AND BINARY content = BINARY %s LIMIT 1",
                            (relation_id, proposed),
                        )
                        if not cursor.fetchone():
                            cursor.execute(
                                "INSERT INTO relation_memory "
                                "(relation_id, category, content, importance, temporal, expires_at, embedding) "
                                f"VALUES (%s, %s, %s, 0.6, %s, {expires_expression}, VEC_FromText(%s))",
                                (relation_id, category, proposed, temporal, ttl_hours, ttl_hours, vector),
                            )
                        cursor.execute(
                            "DELETE FROM user_memory WHERE id = %s AND user_id = %s",
                            (memory_id, user_id),
                        )
                else:
                    from tools.embeddings import embed_one, vec_to_text
                    vector = vec_to_text(embed_one(proposed))
                    if source == "user_memory":
                        cursor.execute("DELETE FROM memory_knowledge_link WHERE memory_id = %s", (memory_id,))
                        cursor.execute(
                            "UPDATE user_memory SET content = %s, embedding = VEC_FromText(%s), "
                            "category = %s, temporal = %s, latitude = NULL, longitude = NULL, "
                            "expires_at = IF(%s IS NULL, NULL, DATE_ADD(NOW(), INTERVAL %s HOUR)), "
                            "enriched = FALSE, enriched_at = NULL, research_version = 0, research_attempted_at = NULL "
                            "WHERE id = %s AND user_id = %s",
                            (proposed, vector, category, temporal, ttl_hours, ttl_hours, memory_id, user_id),
                        )
                        if category == "location":
                            locations_to_geocode.append((memory_id, proposed))
                    else:
                        cursor.execute("DELETE FROM relation_knowledge_link WHERE memory_id = %s", (memory_id,))
                        cursor.execute(
                            "UPDATE relation_memory rm JOIN relations r ON r.id = rm.relation_id "
                            "SET rm.content = %s, rm.embedding = VEC_FromText(%s), rm.category = %s, "
                            "rm.temporal = %s, rm.expires_at = IF(%s IS NULL, NULL, DATE_ADD(NOW(), INTERVAL %s HOUR)), "
                            "rm.enriched = FALSE, rm.enriched_at = NULL "
                            "WHERE rm.id = %s AND r.user_id = %s",
                            (proposed, vector, category, temporal, ttl_hours, ttl_hours, memory_id, user_id),
                        )
                if cursor.rowcount != 1 and action != "move_to_relation":
                    raise RuntimeError("Der Vorschlag konnte nicht angewendet werden.")
            cursor.execute("DELETE FROM review_candidates WHERE job_id = %s AND id = %s", (job_id, candidate_id))
            cursor.execute("SELECT COUNT(*) FROM review_candidates WHERE job_id = %s", (job_id,))
            if cursor.fetchone()[0] == 0:
                cursor.execute("UPDATE review_jobs SET status = 'applied' WHERE id = %s", (job_id,))
            conn.commit()
            applied_count = len(candidates)
        except Exception:
            conn.rollback()
            raise
        finally:
            cursor.close()
    if locations_to_geocode:
        from db.memory import _geocode_location_fact
        for memory_id, content in locations_to_geocode:
            _geocode_location_fact(user_id, content, memory_id)
    return applied_count
