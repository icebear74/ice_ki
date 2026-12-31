"""Explicit, user-scoped memory and knowledge management."""

from db.connection import get_connection


def list_entries(user_id: str, kind: str, query: str = "", offset: int = 0) -> list[dict]:
    with get_connection() as conn:
        cursor = conn.cursor(dictionary=True)
        try:
            if kind == "memory":
                cursor.execute(
                    "SELECT id, category, content, temporal, expires_at, latitude, longitude "
                    "FROM user_memory WHERE user_id = %s AND content LIKE %s "
                    "ORDER BY id LIMIT 100 OFFSET %s",
                    (user_id, f"%{query}%", offset),
                )
            elif kind == "relation-memory":
                cursor.execute(
                    "SELECT rm.id, rm.category, rm.content, rm.temporal, r.name "
                    "FROM relation_memory rm JOIN relations r ON r.id = rm.relation_id "
                    "WHERE r.user_id = %s AND rm.content LIKE %s ORDER BY rm.id LIMIT 100 OFFSET %s",
                    (user_id, f"%{query}%", offset),
                )
            elif kind == "wiki":
                cursor.execute(
                    "SELECT id, title, summary AS content FROM wiki_cache "
                    "WHERE title LIKE %s ORDER BY id LIMIT 100 OFFSET %s",
                    (f"%{query}%", offset),
                )
            else:
                raise ValueError("Unbekannte Datenart.")
            return cursor.fetchall()
        finally:
            cursor.close()


def _owned_memory(cursor, user_id: str | None, kind: str, memory_id: int) -> bool:
    if kind == "memory":
        sql = "SELECT id FROM user_memory WHERE id = %s"
    elif kind == "relation-memory":
        sql = (
            "SELECT rm.id FROM relation_memory rm JOIN relations r ON r.id = rm.relation_id "
            "WHERE rm.id = %s"
        )
    else:
        raise ValueError("Unbekannte Erinnerungsart.")
    params = (memory_id,)
    if user_id is not None:
        sql += " AND user_id = %s"
        params = (memory_id, user_id)
    cursor.execute(sql + " FOR UPDATE", params)
    return cursor.fetchone() is not None


def memory_links(user_id: str, kind: str, memory_id: int) -> list[dict] | None:
    with get_connection() as conn:
        cursor = conn.cursor(dictionary=True)
        try:
            if not _owned_memory(cursor, user_id, kind, memory_id):
                return None
            table = "memory_knowledge_link" if kind == "memory" else "relation_knowledge_link"
            cursor.execute(
                f"SELECT w.id, w.title, w.summary AS content FROM {table} l "
                "JOIN wiki_cache w ON w.id = l.cache_id WHERE l.memory_id = %s ORDER BY w.id",
                (memory_id,),
            )
            return cursor.fetchall()
        finally:
            cursor.close()


def delete_entry(user_id: str | None, kind: str, entry_id: int, *, links_only: bool = False,
                 cache_id: int | None = None) -> bool:
    with get_connection() as conn:
        cursor = conn.cursor()
        try:
            if kind == "wiki":
                if user_id is not None or links_only:
                    raise ValueError("Globale Wiki-Artikel dürfen nur Administratoren löschen.")
                cursor.execute("SELECT id FROM wiki_cache WHERE id = %s FOR UPDATE", (entry_id,))
                if not cursor.fetchone():
                    return False
                cursor.execute("DELETE FROM wiki_chunks WHERE article_id = %s", (entry_id,))
                cursor.execute(
                    "DELETE FROM image_reference WHERE ref_table = 'wiki_cache' AND ref_id = %s",
                    (entry_id,),
                )
                cursor.execute("DELETE FROM wiki_cache WHERE id = %s", (entry_id,))
            else:
                if not _owned_memory(cursor, user_id, kind, entry_id):
                    return False
                table = "memory_knowledge_link" if kind == "memory" else "relation_knowledge_link"
                if links_only:
                    sql = f"DELETE FROM {table} WHERE memory_id = %s"
                    params = (entry_id,)
                    if cache_id is not None:
                        sql += " AND cache_id = %s"
                        params = (entry_id, cache_id)
                    cursor.execute(sql, params)
                    if cache_id is not None and cursor.rowcount == 0:
                        return False
                else:
                    memory_table = "user_memory" if kind == "memory" else "relation_memory"
                    cursor.execute(
                        "DELETE FROM image_reference WHERE ref_table = %s AND ref_id = %s",
                        (memory_table, entry_id),
                    )
                    cursor.execute(f"DELETE FROM {memory_table} WHERE id = %s", (entry_id,))
            conn.commit()
            return True
        except Exception:
            conn.rollback()
            raise
        finally:
            cursor.close()
