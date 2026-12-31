"""User-scoped background research jobs and their public sources."""

import re

from db.connection import get_connection


def create_job(user_id: str, topic: str, comprehensive: bool) -> int:
    topic = topic.strip().strip("\"' ")
    if not topic or len(topic) > 200:
        raise ValueError("Das Thema muss zwischen 1 und 200 Zeichen lang sein.")
    with get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute(
            "INSERT INTO research_jobs (user_id, topic, comprehensive) VALUES (%s, %s, %s)",
            (user_id, topic, comprehensive),
        )
        job_id = cursor.lastrowid
        conn.commit()
        cursor.close()
    return job_id


def statistics(user_id: str) -> dict:
    with get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT COUNT(*) FROM user_memory WHERE user_id = %s", (user_id,))
        memories = cursor.fetchone()[0]
        cursor.execute(
            "SELECT COUNT(DISTINCT l.cache_id) FROM memory_knowledge_link l "
            "JOIN user_memory m ON m.id = l.memory_id WHERE m.user_id = %s",
            (user_id,),
        )
        sources = cursor.fetchone()[0]
        cursor.execute(
            "SELECT j.id, j.topic, j.status, COUNT(a.cache_id), j.error "
            "FROM research_jobs j LEFT JOIN research_job_articles a ON a.job_id = j.id "
            "WHERE j.user_id = %s GROUP BY j.id, j.topic, j.status, j.error ORDER BY j.id DESC LIMIT 5",
            (user_id,),
        )
        jobs = cursor.fetchall()
        cursor.close()
    return {"memories": memories, "sources": sources, "jobs": jobs}


def context_for_message(user_id: str, message: str) -> str:
    def normalize(text: str) -> str:
        return re.sub(r"[^\w]+", "", text.casefold())

    text = normalize(message)
    if not text:
        return ""
    with get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute(
            "SELECT j.topic, w.title, w.summary, w.source_url "
            "FROM research_jobs j JOIN research_job_articles a ON a.job_id = j.id "
            "JOIN wiki_cache w ON w.id = a.cache_id "
            "WHERE j.user_id = %s AND j.status = 'completed' "
            "ORDER BY j.id DESC, w.id LIMIT 100",
            (user_id,),
        )
        rows = cursor.fetchall()
        cursor.close()
    relevant = [row for row in rows if normalize(row[0]) and normalize(row[0]) in text][:5]
    if not relevant:
        return ""
    lines = ["Gespeicherte Hintergrundrecherche (allgemeine Quellen, keine persönlichen Fakten):"]
    lines.extend(f"- {title}: {summary[:500]} (Quelle: {url or 'Wikipedia'})" for _, title, summary, url in relevant)
    return "\n".join(lines)
