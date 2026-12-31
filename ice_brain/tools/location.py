"""
Standort-Verwaltung – aktiven Standort des Benutzers aus user_memory lesen.
"""

from __future__ import annotations

import logging
import re
from datetime import datetime, timezone
from typing import Any

logger = logging.getLogger(__name__)

# Regex to extract coordinates embedded in content text.
# Matches "📍 51.5672, 6.7331" or "📍51.5672,6.7331" etc.
_COORD_RE = re.compile(r"📍\s*(-?[\d.]+),\s*(-?[\d.]+)")


def get_active_location(user_id: str) -> dict[str, Any] | None:
    """Gibt den aktiven Standort des Benutzers zurück.

    Liest aus der user_memory-Tabelle (category='location') und priorisiert:
    1. Temporärer Standort (has expires_at, not expired) – z.B. Reise
    2. Permanenter Heimatstandort (expires_at IS NULL)

    Koordinaten werden per Regex aus dem Content-Text extrahiert (📍 lat, lon).
    Fehlende Koordinaten werden bei Bedarf geocodiert und gespeichert.

    Rückgabe:
        {
            "content": str,
            "latitude": float,
            "longitude": float,
            "expires_at": datetime | None,
        }
        oder None wenn kein Standort gespeichert ist.
    """
    try:
        from db.connection import get_connection  # noqa: PLC0415

        with get_connection() as conn:
            cursor = conn.cursor()
            now_utc = datetime.now(tz=timezone.utc)

            # Lade Standort-Einträge die bereits mit 📍 geocoded wurden
            cursor.execute(
                """
                SELECT id, content, expires_at, latitude, longitude
                FROM user_memory
                WHERE user_id = %s
                  AND (category = 'location' OR
                       (category = 'preference' AND
                        (LOWER(content) LIKE '%%wohn%% in %%' OR LOWER(content) LIKE '%%lebe in %%')))
                  AND COALESCE(temporal, 'permanent') != 'past'
                  AND (expires_at IS NULL OR expires_at > %s)
                ORDER BY
                    CASE WHEN expires_at IS NOT NULL THEN 0 ELSE 1 END ASC,
                    CASE WHEN LOWER(content) LIKE '%%wohn%%' OR LOWER(content) LIKE '%%lebe in %%' THEN 0 ELSE 1 END,
                    updated_at DESC
                LIMIT 10
                """,
                (user_id, now_utc),
            )
            rows = cursor.fetchall()
            cursor.close()

        if not rows:
            return None

        # Ersten gültigen Eintrag zurückgeben (temporär vor permanent)
        for row in rows:
            row_id, content, expires_at, lat, lon = row
            from tools.geocoding import location_place_name
            if not location_place_name(content or ""):
                continue

            # Koordinaten per Regex aus dem Content extrahieren
            coord_match = _COORD_RE.search(content or "")
            if lat is None or lon is None:
                if coord_match:
                    try:
                        lat, lon = map(float, coord_match.groups())
                    except ValueError:
                        logger.warning("Invalid coordinates in location %d", row_id)
                        continue
                else:
                    from db.memory import _geocode_location_fact
                    resolved = _geocode_location_fact(user_id, content, row_id)
                    if not resolved:
                        continue
                    lat, lon = resolved["latitude"], resolved["longitude"]
                    content = resolved["content"]
            lat, lon = float(lat), float(lon)
            if not (-90 <= lat <= 90 and -180 <= lon <= 180):
                logger.warning("Out-of-range coordinates in location %d", row_id)
                continue

            # Abgelaufene temporäre Einträge überspringen
            if expires_at is not None:
                if isinstance(expires_at, datetime):
                    exp = expires_at
                    if exp.tzinfo is None:
                        exp = exp.replace(tzinfo=timezone.utc)
                    if exp <= now_utc:
                        continue
                else:
                    continue  # Ungültiger expires_at-Typ

            return {
                "content": content or "",
                "latitude": lat,
                "longitude": lon,
                "expires_at": expires_at,
            }

        return None

    except Exception as exc:  # noqa: BLE001
        logger.warning("get_active_location fehlgeschlagen für user %r: %s", user_id, exc)
        return None
