# ice_brain

> Zusammenführung in Arbeit: Das [Menü](menu/README.md) mit zentralem
> MariaDB-Login und Rechteverwaltung ist vorhanden. Sichere Modulanbindung
> und GPU-Koordination fehlen noch; alle Menümodule sind deshalb gesperrt. Die unten
> beschriebenen Deployments bleiben eigenständig und sind kein sicherer
> gemeinsamer Zugang; siehe [Projektstatus](../README.md#ice_brain-stand-der-zusammenführung).

Lokaler AI-Assistent mit RAG, Memory, Wikipedia-Cache und Multi-Modell-Routing.

## Gemeinsames Setup und Datenablage

Auf dem Ziel-Node aus dem Repository:

```bash
cd ice_brain
sudo bash deploy.sh 192.168.188.8:5000 ice-nas
```

Das [Setup](deploy/README.md) richtet die neue Menü-Datenbank, den Login
und die vorbereiteten Chat-/Bild-Deployments ein. Es beendet keine aktiven
Module. Bis zur sicheren Modulanbindung bleiben die neuen GPU-Deployments
auf null Replikas und die Menüeinträge ausgegraut.

Alle neuen Ressourcen liegen im Namespace `ice-brain`. Im Admin-Menü
können die benötigten Modelle vorab mit Fortschrittsanzeige heruntergeladen
und API-Keys verschlüsselt gespeichert werden. Der zufällige lokale
Schlüssel wird beim Setup einmalig erzeugt und muss zusammen mit der
Datenbank gesichert werden; siehe [Menü](menu/README.md).

Die gesamte Dateiablage verwendet einen gemeinsamen Basisordner:

```text
/mnt/data/ice-brain/
├── menu/
├── chat/                  # Brain-Cache
├── images/
│   ├── data/              # Bild-App, Galerie und Vorlagen
│   └── input/             # gemeinsamer Bild-Upload für App und ComfyUI
├── translation/           # vorhandener Translator
├── 3d/                    # Hunyuan3D-Cache und Ausgaben
├── music/                 # für die spätere Integration vorbereitet
└── shared/models/
    ├── moe/               # MoE-GGUF
    ├── checkpoints/       # gemeinsam verwendbare SDXL-Checkpoints
    └── ollama/            # Übersetzungsmodell für die Bild-App
```

MariaDB selbst bleibt auf ihrem bestehenden Speicher. Alte Datenordner und
PVCs werden nicht gelöscht oder migriert. Vorhandene Modelle in alten
Pfaden werden deshalb nicht automatisch wiederverwendet; neue Downloads
erfolgen erst beim späteren Start des jeweiligen Moduls.

**Ein-GPU-Version mit MoE und neuer separater MariaDB:** Siehe
[`moe_chat/README.md`](moe_chat/README.md#integrierte-version-starten) und
`moe_chat/deploy-brain.sh`. Die nachfolgende Beschreibung dokumentiert die
ältere Zwei-GPU-Einzelinstallation und ist nicht die Konfiguration dieser
integrierten Version.

## Architektur

```
Frontends (WebUI, curl, Telegram, …)
    │
    ▼  OpenAI-kompatible API  POST /v1/chat/completions
    │
┌───────────────────────────────────────────────────┐
│  FastAPI Orchestrator  (server.py)                 │
│  1. User-Memory laden         (MariaDB)            │
│  2. Intent-Klassifikation     (Router, P4)         │
│  3. Wikipedia-Tool            (Cache + Live-API)   │
│  4. RAG-Context aufbauen      (vorbereitet)        │
│  5. Haupt-LLM antworten       (P100)               │
│  6. Memory-Extraktion         (async, still)       │
│  7. Enrichment-Loop           (async, alle 30 Min) │
└───────────────────────────────────────────────────┘
       │                │               │
       ▼                ▼               ▼
    P4 GPU          P100 GPU        MariaDB 11.8 LTS
    Router-LLM      Main-LLM       VECTOR + Memory
    Qwen3-4B        Qwen3-8B
```

### Feature-Status

| Feature | Status |
|---|---|
| OpenAI-kompatibler Endpunkt | ✅ aktiv |
| Haupt-LLM (P100) – Qwen3-8B | ✅ aktiv |
| Intent-Router (P4) – Qwen3-4B | ✅ aktiv |
| Auto-Download von GGUF-Modellen | ✅ aktiv |
| MariaDB 11.8 LTS + VECTOR-Typ | ✅ aktiv |
| User-Memory (Extraktion + Recall) | ✅ aktiv |
| Schema-basierte Extraktion (subject-aware) | ✅ aktiv |
| Relations-System (Personen als eigene Entitäten) | ✅ aktiv |
| Relation-Memory (Fakten über Dritte) | ✅ aktiv |
| Semantischer Recall (Vektor-Suche) | ✅ aktiv |
| Core-Memories (immer injiziert) | ✅ aktiv |
| Disambiguierungs-Flow (Beziehungstyp klären) | ✅ aktiv |
| Tool-Use (SEARCH_MEMORY, SEARCH_RELATION, WIKI_SEARCH) | ✅ aktiv |
| Wikipedia-Vorrang (Wiki > Trainingswissen) | ✅ aktiv |
| Fuzzy-Deduplizierung (difflib) | ✅ aktiv |
| Embedding on Write (user_memory + relation_memory) | ✅ aktiv |
| Wikipedia-Tool mit Cache | ✅ aktiv |
| Enrichment-Loop (user_memory + relation_memory) | ✅ aktiv |
| Cleanup-Worker (Duplikate, Widersprüche, Ablauf) | ✅ aktiv |
| Admin-API (/admin/cleanup, /admin/enrichment) | ✅ aktiv |
| Conversation-Log (DB) | ✅ aktiv |
| Test-WebUI | ✅ aktiv |
| Tool-Calls (Wetter, Kalender) | 🔲 Phase 5 |

---

## Setup

### Voraussetzungen

- **MariaDB 11.8 LTS** (Mindestvoraussetzung – nativer VECTOR-Datentyp + HNSW-Index)
- Python 3.11+
- NVIDIA GPU(s) mit CUDA-Support

### 1 – MariaDB User und Datenbank vorbereiten

```sql
-- Als MariaDB-Root ausführen:
CREATE USER 'ice_brain'@'localhost' IDENTIFIED BY 'DEIN_PASSWORT';
GRANT ALL PRIVILEGES ON ice_brain.* TO 'ice_brain'@'localhost';
FLUSH PRIVILEGES;
```

Der Server legt die Datenbank und alle Tabellen **automatisch** beim ersten Start an.

### 2 – config.py erstellen

```bash
cd ice_brain/
cp config.py.example config.py
# Modell-Pfade, MariaDB-Passwort und ggf. Port anpassen
```

### 3 – GGUF-Modelle

| Rolle | Modell | GPU |
|---|---|---|
| Router | Qwen3-4B Q4_K_M | P4 (GPU 1) |
| Main-LLM | Qwen3-8B Q4_K_M | P100 (GPU 0) |

**Auto-Download:** Wenn `hf_repo` und `hf_file` in der `config.py` gesetzt sind und die GGUF-Datei unter `path` nicht existiert, lädt der Server die Modelle beim ersten Start **automatisch** von HuggingFace herunter:

```python
# Auszug aus config.py.example:
MODELS = {
    'router': {
        'path': '/models/Qwen3-4B-Q4_K_M.gguf',
        'hf_repo': 'Qwen/Qwen3-4B-GGUF',
        'hf_file': 'Qwen3-4B-Q4_K_M.gguf',
        ...
    },
    ...
}
```

Manuell mit `huggingface-cli`:
```bash
huggingface-cli download Qwen/Qwen3-4B-GGUF Qwen3-4B-Q4_K_M.gguf --local-dir /models
huggingface-cli download Qwen/Qwen3-8B-GGUF Qwen3-8B-Q4_K_M.gguf --local-dir /models
```

### 4 – Requirements installieren

```bash
pip install -r ice_brain/requirements.txt
```

`llama-cpp-python` mit CUDA-Support:

```bash
CMAKE_ARGS="-DGGML_CUDA=on" pip install llama-cpp-python --upgrade --force-reinstall --no-binary llama-cpp-python --no-cache-dir
```

### 5 – Server starten

```bash
cd ice_brain/
python server.py
# oder:
uvicorn server:app --host 0.0.0.0 --port 8000
```

Browser öffnen: **http://localhost:8000**

---

## Features

### Auto-Download von Modellen

Wenn die GGUF-Datei unter `path` nicht vorhanden ist und `hf_repo` + `hf_file` in der Config gesetzt sind, wird die Datei automatisch von HuggingFace heruntergeladen. Benötigt `huggingface-hub` (ist in `requirements.txt`).

### Wikipedia-Tool mit Cache

Das Modul `tools/wikipedia.py` fragt die deutsche Wikipedia REST API ab und speichert Ergebnisse in der MariaDB-Tabelle `wiki_cache`.

- `wiki_search(query, limit=3)` – Suche + Zusammenfassungen
- `wiki_summary(title)` – Einzelartikel
- `wiki_refresh(title)` – Cache-Eintrag invalidieren und neu laden

Bei normalen Nachrichten werden automatische Recherchen nur für erkennbare
Fragen gestartet; direkte Wikipedia-Links und ausdrückliche Aktualisierungs-
oder Korrekturhinweise werden weiterhin berücksichtigt. Suchtreffer werden
verworfen, wenn der Artikeltitel nicht zu den Begriffen der Anfrage passt.
Porträts erscheinen nur, wenn der Titel exakt dem erfragten Thema entspricht;
bloße Namen und Gesprächsfragmente lösen keine blinde Bildsuche aus.

Die `keywords`-Spalte in `wiki_cache` enthält lesbare Stichpunkte (z. B. "Espresso, Kaffee, Zubereitung, Crema"), damit Einträge manuell in der DB gefunden und bei Bedarf gelöscht werden können.

### Enrichment-Loop (Background)

Der Worker `workers/enrichment.py` prüft alle fünf Minuten persönliche
Erinnerungen der Kategorien preference, hobby, personal und experience. Er
ermittelt kurze Suchbegriffe, ruft Wikipedia-Artikel und ausgewählte tatsächlich
verlinkte Artikel ab und verknüpft diese mit der jeweiligen Erinnerung.
Im integrierten Deployment übernimmt ein separates GPU-Modell die Extraktion
und Recherche. Weitere Details und Datenschutzhinweise stehen in
`moe_chat/README.md`.

### Fuzzy-Deduplizierung

`_find_similar()` in `db/memory.py` verwendet jetzt zweistufiges Matching:
1. Schnelles Wort-Matching (wie bisher)
2. Fuzzy-Vergleich via `difflib.SequenceMatcher` (Schwellwert 0.75)

Das verhindert doppelte Einträge bei Tippfehlern (z. B. "Phantasieland" → wird als "Phantasialand" erkannt und aktualisiert statt neu eingefügt).

---

## API

### Chat

```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "main",
    "messages": [{"role": "user", "content": "Hallo!"}]
  }'
```

### Health

```bash
curl http://localhost:8000/health
```

---

## Verzeichnisstruktur

```
ice_brain/
├── README.md
├── requirements.txt
├── config.py.example        ← Template; als config.py kopieren
├── server.py                ← FastAPI Entry Point (Tool-Use, Admin-API, Disambiguierung)
├── llm_manager.py           ← GGUF-Modelle laden + Auto-Download
├── router.py                ← Intent-Klassifikation
├── models.py                ← Pydantic-Schemas
├── db/
│   ├── __init__.py
│   ├── connection.py        ← MariaDB Pool + Auto-Init
│   ├── memory.py            ← User-Memory: schema-basierte Extraktion, semantischer Recall
│   ├── relations.py         ← Relations-System: CRUD für Personen + relation_memory
│   ├── users.py             ← Auth, Timezone
│   ├── wiki.py              ← Wiki-Cache + Vektorsuche
│   └── schema.sql           ← Tabellen (MariaDB 11.8, VECTOR(768))
├── tools/
│   ├── __init__.py
│   ├── embeddings.py        ← paraphrase-multilingual-mpnet-base-v2 (768-dim)
│   ├── dummy_weather.py     ← Beispiel-Tool (Dummy)
│   └── wikipedia.py         ← Wikipedia REST API + MariaDB-Cache
├── workers/
│   ├── __init__.py
│   ├── enrichment.py        ← Background Knowledge Enrichment (user_memory + relation_memory)
│   └── cleanup.py           ← Cleanup Worker (Duplikate, Widersprüche, Ablauf)
└── web/
    └── index.html           ← Test-WebUI (kein Framework)
```
