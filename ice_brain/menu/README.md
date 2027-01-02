# Zentrales Menue: erste Ausbaustufe

CPU-only FastAPI-Oberflaeche mit MariaDB-Login, persistierten Sitzungen
(12 Stunden), Benutzerverwaltung und individuellen Modulrechten:
`use`, `advanced`, `manage`. Neue Benutzer erhalten keine Rechte.
Administratoren verwalten die Rechte. Passwoerter werden mit gesalzenem
PBKDF2-SHA256 gespeichert, Sitzungstokens nur als SHA256-Hash.

Die existierende MariaDB kann verwendet werden, aber dieses Menue benoetigt
eine **separate neue Datenbank** und einen darauf begrenzten DB-Benutzer.
Es legt `menu_users`, `menu_sessions`, `menu_permissions` und `menu_secrets` an.
Es migriert oder loescht keine bisherigen Daten.

Erforderliche Umgebungsvariablen:

- `ICE_MENU_DB_HOST`, `ICE_MENU_DB_NAME`, `ICE_MENU_DB_USER`,
  `ICE_MENU_DB_PASSWORD`: Verbindung zur neuen Datenbank.
- `ICE_MENU_ADMIN_PASSWORD`: initiales Adminpasswort mit mindestens 12 Zeichen;
  wird ausschliesslich bei leerer Benutzertabelle verwendet. Als Secret
  bereitstellen, nicht in Git oder einer ConfigMap speichern.
- `ICE_MENU_KEY_FILE`: Pfad zum lokalen Verschluesselungsschluessel.
- `ICE_MENU_DATA_ROOT`: gemeinsamer Datenordner (im Container `/storage`).

Gemeinsamer Einstieg auf dem Ziel-Node: aus `ice_brain/`
`sudo bash deploy.sh 192.168.188.8:5000 ice-nas`.
Details stehen in [deploy/README.md](../deploy/README.md).
Das Setup erstellt die neue Datenbank und stellt die Variablen als
Kubernetes Secret bereit; die Verbindung muss nicht manuell konfiguriert werden.

Lokaler Entwicklungsstart aus `ice_brain/`: `uvicorn menu.app:app --host 127.0.0.1 --port 8000`.
Docker-Build aus `ice_brain/`: `docker build -f menu/Dockerfile -t ice-brain-menu .`.
Nur hinter HTTPS und in einem abgesicherten Netzwerk bereitstellen.

## Modell-Preloader

Administratoren koennen die Modelle einzeln oder gesammelt vorladen.
Dateikataloge stammen aus `moe_chat/models.json` und
`comfyui_webui/deploy/models.json`; freie Download-URLs sind nicht erlaubt.
Das Menue zeigt Warteschlange, Byte-Fortschritt, Pruefung, Abbruch und Fehler.
Die Downloads laufen seriell im Hintergrund ohne GPU. Bei einem Neustart
werden unterbrochene Auftraege als Fehler markiert und koennen erneut
gestartet werden. Bereits vorhandene Dateien werden anhand ihrer Pruefsumme
geprueft und nicht erneut heruntergeladen oder ungefragt ueberschrieben.
Das Menue laeuft als einzelne Recreate-Instanz; eigene abgebrochene
Download-Teildateien werden beim Neustart entfernt. Verifizierte Cachedateien
koennen auch ohne Netzwerk erneut geprueft werden.

Die SDXL-Quellen sind auf Revision und SHA256 gepinnt. Die Chat-Kataloge
werden beim Vorladen gegen die bekannte Hugging-Face-Quelle aufgeloest;
Revision und Datei-Pruefsummen werden fuer diesen Auftrag festgehalten.
Das Hintergrundmodell und Embeddings landen direkt im Hugging-Face-Cache
des Brain-Containers. Ollama erhaelt gepruefte Registry-Blobs und das passende
Manifest in seinem eigenen Cacheformat, nicht eine beliebige GGUF-Datei.
Der integrierte Chat erwartet den vorgeladenen GGUF-Cache; sein Brain arbeitet
offline aus den vorgeladenen Hugging-Face-Dateien.

Netzwerkzugang ist fuer Katalogaufloesung und Downloads erforderlich.
Ein fehlender Gesamtumfang wird nicht als Prozentzahl geschaetzt.
Abbrechen wirkt beim naechsten Datenblock bzw. nach Ablauf des Netzwerk-
Timeouts; unfertige `.part`-Dateien werden entfernt.

## API-Keys

Die Admin-Seite speichert API-Keys mit authentifizierter Fernet-Verschluesselung
in MariaDB. Nur der Downloadworker liest den Hugging-Face-Key intern.
Die weiteren angebotenen Dienste sind fuer spaetere Modulanbindungen vorbereitet;
deren Keys werden noch nicht an eigenstaendige Module weitergegeben.
Die API zeigt ausschliesslich den Speicherstatus und eine feste Maske.

Das Setup erzeugt einmalig `/mnt/data/ice-brain/menu/encryption.key`,
UID/GID 10001, Dateimodus 0400. Er wird nicht in einem zusaetzlichen Kubernetes
Secret gespeichert und bei erneutem Setup nicht ersetzt. Fehlt er bei
vorhandenen verschluesselten Einstellungen, bricht das Setup ab.
**Datenbank und Schluessel separat sichern.** Ohne Originalschluessel sind
gespeicherte API-Keys nicht wiederherstellbar.

## Bewusst noch gesperrt

Alle Module bleiben ausgegraut, auch fuer Administratoren. Es gibt **keinen
ungeschuetzten Link** zu den alten NodePorts und keine Behauptung, ein Modell
sei geladen. Die Rechteverwaltung bereitet die Integration vor, setzt aber
noch keine Rechte in den eigenstaendigen Anwendungen durch.

Naechster Schritt: authentifizierte Modulanbindung,
intern geschuetzte Dienste und GPU-Koordination. Erst danach Module aktivieren.
Diese Koordination muss serverseitig laufende Jobs und aktive Benutzer
beruecksichtigen, Wechsel serialisieren und Belegung nach fuenf Minuten
echter Benutzer-Inaktivitaet freigeben, ohne laufende Jobs abzubrechen.
Die bisherigen Deployments werden von dieser Ausbaustufe nicht veraendert.
