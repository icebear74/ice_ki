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


def get_review(user_id: str, job_id: int | None = None) -> tuple | None:
    with get_connection() as conn:
        cursor = conn.cursor()
        query = (
            "SELECT id, days, status, checked_count, error, model_name FROM review_jobs "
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
            "SELECT action, source, memory_id, content, proposed_content, reason, evidence, category "
            "FROM review_candidates WHERE job_id = %s ORDER BY id",
            (job[0],),
        )
        candidates = cursor.fetchall()
        cursor.close()
    return (*job, candidates)


def apply_review(user_id: str, job_id: int) -> int:
    """Atomically apply unchanged, user-owned candidates after confirmation."""
    with get_connection() as conn:
        cursor = conn.cursor()
        try:
            cursor.execute(
                "SELECT status FROM review_jobs WHERE id = %s AND user_id = %s FOR UPDATE",
                (job_id, user_id),
            )
            row = cursor.fetchone()
            if not row or row[0] != "completed":
                raise ValueError("Die abgeschlossene Vorschau wurde nicht gefunden oder bereits angewendet.")
            cursor.execute(
                "SELECT action, source, memory_id, cache_id, content, memory_updated_at, proposed_content, category "
                "FROM review_candidates WHERE job_id = %s ORDER BY id",
                (job_id,),
            )
            candidates = cursor.fetchall()
            for action, source, memory_id, cache_id, content, updated_at, proposed, category in candidates:
                if action not in {"add", "delete", "replace", "unlink"}:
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
                    if source != "user_memory" or category not in {"personal", "preference", "hobby", "relationship", "experience"} or not proposed:
                        raise ValueError("Die Vorschau enthält einen ungültigen neuen Fakt.")
                    cursor.execute(
                        "SELECT id FROM user_memory WHERE user_id = %s AND BINARY content = BINARY %s LIMIT 1",
                        (user_id, proposed),
                    )
                    if cursor.fetchone():
                        raise ValueError("Ein vorgeschlagener neuer Fakt existiert bereits. Bitte erneut analysieren.")
                    continue
                if action == "replace" and not proposed:
                    raise ValueError("Die Vorschau enthält eine ungültige Änderung.")
                if action == "replace" and category is not None and (source != "user_memory" or category not in {"hobby", "preference", "experience"}):
                    raise ValueError("Die Vorschau enthält eine ungültige Kategorie.")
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
            for action, source, memory_id, cache_id, _, _, proposed, category in candidates:
                if action == "delete" and source == "user_memory":
                    cursor.execute("DELETE FROM user_memory WHERE id = %s AND user_id = %s", (memory_id, user_id))
                elif action == "delete":
                    cursor.execute(
                        "DELETE rm FROM relation_memory rm JOIN relations r ON r.id = rm.relation_id "
                        "WHERE rm.id = %s AND r.user_id = %s",
                        (memory_id, user_id),
                    )
                elif action == "unlink":
                    table = "memory_knowledge_link" if source == "memory_knowledge_link" else "relation_knowledge_link"
                    cursor.execute(f"DELETE FROM {table} WHERE memory_id = %s AND cache_id = %s", (memory_id, cache_id))
                else:
                    from tools.embeddings import embed_one, vec_to_text
                    vector = vec_to_text(embed_one(proposed))
                    if action == "add":
                        cursor.execute(
                            "INSERT INTO user_memory (user_id, category, content, importance, embedding) "
                            "VALUES (%s, %s, %s, 0.6, VEC_FromText(%s))",
                            (user_id, category, proposed, vector),
                        )
                    elif source == "user_memory":
                        cursor.execute("DELETE FROM memory_knowledge_link WHERE memory_id = %s", (memory_id,))
                        cursor.execute(
                            "UPDATE user_memory SET content = %s, embedding = VEC_FromText(%s), "
                            "category = COALESCE(%s, category), "
                            "temporal = IF(%s IS NULL, temporal, 'permanent'), "
                            "expires_at = IF(%s IS NULL, expires_at, NULL), "
                            "enriched = FALSE, enriched_at = NULL, research_version = 0, research_attempted_at = NULL "
                            "WHERE id = %s AND user_id = %s",
                            (proposed, vector, category, category, category, memory_id, user_id),
                        )
                    else:
                        cursor.execute("DELETE FROM relation_knowledge_link WHERE memory_id = %s", (memory_id,))
                        cursor.execute(
                            "UPDATE relation_memory rm JOIN relations r ON r.id = rm.relation_id "
                            "SET rm.content = %s, rm.embedding = VEC_FromText(%s), rm.enriched = FALSE, rm.enriched_at = NULL "
                            "WHERE rm.id = %s AND r.user_id = %s",
                            (proposed, vector, memory_id, user_id),
                        )
                if cursor.rowcount != 1:
                    raise RuntimeError("Die Erinnerung konnte nicht gelöscht werden.")
            cursor.execute("UPDATE review_jobs SET status = 'applied' WHERE id = %s", (job_id,))
            conn.commit()
            return len(candidates)
        except Exception:
            conn.rollback()
            raise
        finally:
            cursor.close()
