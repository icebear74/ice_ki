"""Container configuration; credentials come from Kubernetes Secrets."""

import os

MODELS = {}
MYSQL = {
    "host": os.environ["ICE_DB_HOST"],
    "port": int(os.environ.get("ICE_DB_PORT", "3306")),
    "user": os.environ["ICE_DB_USER"],
    "password": os.environ["ICE_DB_PASSWORD"],
    "database": os.environ["ICE_DB_NAME"],
    "pool_size": 5,
}
ADMIN_USER = "admin"
EMBEDDING_MODEL = {"gpu": None}
