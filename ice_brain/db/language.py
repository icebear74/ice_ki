"""Explicit per-user response language, stored as a core memory."""

import re

from db.connection import get_connection

_CATEGORY = "response_language"
_LANGUAGE = r"[^\W\d_]+(?:-[^\W\d_]+)*"
_PREFERENCE = re.compile(
    rf"\s*ich\s+(?:bevorzuge|möchte|moechte)\s+antworten\s+(?:in|auf)\s+({_LANGUAGE})\s*[.!]?\s*",
    re.IGNORECASE,
)


def parse_language_preference(message: str) -> str | None:
    match = _PREFERENCE.fullmatch(message)
    if not match or len(match.group(1)) > 40:
        return None
    return match.group(1).capitalize()


def get_response_language(user_id: str) -> str | None:
    with get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute(
            "SELECT content FROM user_memory WHERE user_id = %s AND category = %s "
            "ORDER BY updated_at DESC, id DESC LIMIT 1",
            (user_id, _CATEGORY),
        )
        row = cursor.fetchone()
        cursor.close()
    if row is None:
        return None
    if not re.fullmatch(_LANGUAGE, row[0]) or len(row[0]) > 40:
        raise ValueError("Invalid stored response language")
    return row[0]


def set_response_language(user_id: str, language: str) -> None:
    if not re.fullmatch(_LANGUAGE, language) or len(language) > 40:
        raise ValueError("Invalid response language")
    with get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT user_id FROM users WHERE user_id = %s FOR UPDATE", (user_id,))
        if cursor.fetchone() is None:
            raise ValueError("Unknown user")
        cursor.execute(
            "SELECT id FROM user_memory WHERE user_id = %s AND category = %s "
            "ORDER BY id LIMIT 1 FOR UPDATE",
            (user_id, _CATEGORY),
        )
        row = cursor.fetchone()
        if row:
            cursor.execute(
                "UPDATE user_memory SET content = %s, importance = 1, is_core = TRUE, "
                "temporal = 'permanent', expires_at = NULL WHERE id = %s",
                (language, row[0]),
            )
        else:
            cursor.execute(
                "INSERT INTO user_memory (user_id, category, content, importance, is_core, temporal) "
                "VALUES (%s, %s, %s, 1, TRUE, 'permanent')",
                (user_id, _CATEGORY, language),
            )
        conn.commit()
        cursor.close()
