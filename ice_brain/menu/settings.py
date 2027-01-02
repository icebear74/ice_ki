"""Encrypted service credentials; plaintext is only used by internal workers."""

import os
from pathlib import Path

from cryptography.fernet import Fernet, InvalidToken

from .keyfile import read_key

SERVICES = {
    "huggingface": "Hugging Face (Modell-Downloads)",
    "civitai": "Civitai (fuer spaetere Modellquellen)",
    "research": "Recherche (fuer spaetere API-Anbindung)",
    "music": "Musik (fuer spaetere API-Anbindung)",
}


class Settings:
    def __init__(self, connection, key_path=None):
        self.connection = connection
        self.cipher = Fernet(read_key(key_path or os.environ["ICE_MENU_KEY_FILE"]))

    def list(self):
        with self.connection() as db:
            cursor = db.cursor()
            cursor.execute("SELECT service FROM menu_secrets")
            configured = {row[0] for row in cursor.fetchall()}
        return [
            {"service": service, "name": name, "configured": service in configured,
             "masked": "********" if service in configured else ""}
            for service, name in SERVICES.items()
        ]

    def save(self, service, value):
        if service not in SERVICES:
            raise ValueError("Unbekannter Dienst.")
        with self.connection() as db:
            cursor = db.cursor()
            if value is None:
                cursor.execute("DELETE FROM menu_secrets WHERE service=%s", (service,))
            else:
                if not value.strip():
                    raise ValueError("API-Key darf nicht leer sein.")
                encrypted = self.cipher.encrypt(value.strip().encode()).decode()
                cursor.execute(
                    """INSERT INTO menu_secrets (service,ciphertext) VALUES (%s,%s)
                       ON DUPLICATE KEY UPDATE ciphertext=VALUES(ciphertext)""",
                    (service, encrypted),
                )

    def get_internal(self, service):
        if service not in SERVICES:
            raise ValueError("Unbekannter Dienst.")
        with self.connection() as db:
            cursor = db.cursor()
            cursor.execute("SELECT ciphertext FROM menu_secrets WHERE service=%s", (service,))
            row = cursor.fetchone()
        if row is None:
            return ""
        try:
            return self.cipher.decrypt(row[0].encode()).decode()
        except InvalidToken as exc:
            raise ValueError("API-Key kann nicht entschluesselt werden. Originalschluessel wiederherstellen.") from exc
