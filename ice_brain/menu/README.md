# Zentrales Menue: erste Ausbaustufe

CPU-only FastAPI-Oberflaeche mit MariaDB-Login, persistierten Sitzungen
(12 Stunden), Benutzerverwaltung und individuellen Modulrechten:
`use`, `advanced`, `manage`. Neue Benutzer erhalten keine Rechte.
Administratoren verwalten die Rechte. Passwoerter werden mit gesalzenem
PBKDF2-SHA256 gespeichert, Sitzungstokens nur als SHA256-Hash.

Die existierende MariaDB kann verwendet werden, aber dieses Menue benoetigt
eine **separate neue Datenbank** und einen darauf begrenzten DB-Benutzer.
Es legt nur `menu_users`, `menu_sessions` und `menu_permissions` an.
Es migriert oder loescht keine bisherigen Daten.

Erforderliche Umgebungsvariablen:

- `ICE_MENU_DB_HOST`, `ICE_MENU_DB_NAME`, `ICE_MENU_DB_USER`,
  `ICE_MENU_DB_PASSWORD`: Verbindung zur neuen Datenbank.
- `ICE_MENU_ADMIN_PASSWORD`: initiales Adminpasswort mit mindestens 12 Zeichen;
  wird ausschliesslich bei leerer Benutzertabelle verwendet. Als Secret
  bereitstellen, nicht in Git oder einer ConfigMap speichern.

Gemeinsamer Einstieg auf dem Ziel-Node: aus `ice_brain/`
`sudo bash deploy.sh 192.168.188.8:5000 ice-nas`.
Details stehen in [deploy/README.md](../deploy/README.md).
Das Setup erstellt die neue Datenbank und stellt die Variablen als
Kubernetes Secret bereit; die Verbindung muss nicht manuell konfiguriert werden.

Lokaler Entwicklungsstart aus `ice_brain/`: `uvicorn menu.app:app --host 127.0.0.1 --port 8000`.
Docker-Build: `docker build -t ice-brain-menu menu/`.
Nur hinter HTTPS und in einem abgesicherten Netzwerk bereitstellen.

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
