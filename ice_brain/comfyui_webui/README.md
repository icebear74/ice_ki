# comfyui_webui

> Das gemeinsame Setup liegt in `../deploy.sh`; Modelle werden im Menü
> vorgeladen. Das hier beschriebene direkte Deployment bleibt ein separater
> Einstieg mit eigener Anmeldung und NodePort, nicht die zentrale Modulanbindung.

Lokale Python-Weboberfläche für:

1. Deutscher Prompt → Übersetzung nach Englisch über **Ollama**
2. Übergabe des übersetzten Prompts an **ComfyUI** zur Bildgenerierung
3. Benutzerverwaltung mit Rollen (admin / user)
4. Template-Freigabe-System: Admins können Workflow-Templates testen und freigeben

## Komplettes Kubernetes-Deployment

`deploy.sh` baut und veröffentlicht die WebUI und ComfyUI, installiert Ollama
als separaten CPU-Dienst. Checkpoints und Ollama-Modell müssen zuvor im
zentralen Menü vorgeladen werden; die Starthelfer prüfen den Cache und laden
fehlende Modelle in dieser Konfiguration nicht selbst nach. Auf einem neuen
Datenverzeichnis stehen danach die Vorlagen **Juggernaut XIII Ragnarok** und
**RealVisXL V5.0** ohne Workflow-Import zur Auswahl. Standardmäßig prüft das
Skript anschließend die Übersetzung und erzeugt mit **beiden** Modellen je ein
1024×1024-Testbild mit zwei Steps. Das ist ein Funktionstest, keine
Qualitätsbewertung.

### Vorhandene Bilder bearbeiten

Im Generieren-Tab kann ein PNG-, JPG- oder WebP-Bild ausgewählt und mit einem
deutschen Änderungsprompt bearbeitet werden. Der Browser richtet das Bild auf
maximal 1024 Pixel Kantenlänge aus; die UI wählt wie bei Text-zu-Bild das
Checkpoint-Mapping. Die Eingriffsstärke steuert ComfyUIs SDXL-Img2Img-Ablauf
(`LoadImage` → `VAEEncode` → `KSampler` → `VAEDecode`); geringer Wert erhält
mehr vom Ausgangsbild, hoher Wert lässt mehr neu erzeugen. Das gesamte Bild
wird bearbeitet. Masken/Inpainting sind noch nicht Teil dieser Funktion.

Die Bearbeitung nutzt Juggernaut XIII Ragnarok oder RealVisXL V5.0; ein
separates großes Bild-Edit-Modell ist nicht nötig. Beide sind SDXL-Checkpoints
und werden auch für Text-zu-Bild verwendet. Quellen:
[Juggernaut XIII Ragnarok](https://huggingface.co/Kandoo/Juggernaut-XL-Ragnarok),
[RealVisXL V5.0](https://huggingface.co/SG161222/RealVisXL_V5.0).
RealVisXL beschreibt selbst, dass es SFW- und NSFW-Bilder erzeugen kann.
Die Anwendung fügt keinen zusätzlichen Inhaltsfilter hinzu; Modellverhalten
und jeweilige Lizenzbedingungen gelten weiterhin.

Das Eingabebild wird auf dem Server nicht dauerhaft archiviert. Es wird
vorübergehend zwischen WebUI und ComfyUI geteilt und nach Abschluss des
Auftrags gelöscht. Bei einem abgebrochenen Auftrag wird es beim nächsten
WebUI-Start entfernt, wenn es älter als sieben Tage ist. Erforderlich ist daher
das gemeinsame Verzeichnis `/mnt/data/ice-brain/images/input`, das das
Deploy-Skript in beide Container einbindet.

Voraussetzungen auf dem **Kubernetes-GPU-Node**:

- Ein laufender Kubernetes-/K3s-Cluster mit `kubectl`, NVIDIA-Treiber,
  NVIDIA-Device-Plugin und RuntimeClass `nvidia`; die P100 muss für Kubernetes
  als `nvidia.com/gpu` verfügbar sein. Der Container verwendet PyTorch 2.5.1
  mit CUDA 12.4. Der Node-Treiber muss dazu kompatibel sein.
- Docker, `curl`, `python3`, `nvidia-smi`, `findmnt` und eine erreichbare
  Registry. Der Kubernetes-Node muss die Registry ebenfalls erreichen können;
  eine reine HTTP-Registry muss in dessen Container-Runtime als solche
  eingerichtet sein.
- `/mnt/data` ist ein eigener Mount mit mindestens 17 GiB freiem Platz für
  noch nicht vorhandene Modelle; im Docker-Root werden mindestens 10 GiB
  freier Platz für den Image-Build benötigt. Das Skript erstellt `/mnt/data/ice-brain/shared/models` und
  `/mnt/data/ice-brain/images/data` bei Bedarf mit UID/GID 10001. Existierende
  Verzeichnisse mit anderer Eigentümerschaft werden **nicht** verändert.
- Internetzugang von Docker-Build und Pods zu GitHub, PyPI, PyTorch, Docker
  Hub, Ollama und Hugging Face. Es gelten die Nutzungsbedingungen von
  [Juggernaut Ragnarok](https://huggingface.co/Kandoo/Juggernaut-XL-Ragnarok)
  und [RealVisXL](https://huggingface.co/SG161222/RealVisXL_V5.0).

Auf dem Ziel-Node ausführen:

```bash
cd ice_brain/comfyui_webui
./deploy.sh
```

Falls ein Hugging-Face-Token benötigt wird, kann er über eine vorhandene
ConfigMap `comfyui-huggingface` im Namespace `ice-brain` mit dem Schlüssel
`HF_TOKEN` eingebunden werden. Alternativ legt das Skript die ConfigMap an,
wenn es mit `HF_TOKEN_FILE=/sicherer/pfad/hf-token ./deploy.sh` aufgerufen
wird. Der Token steht dabei in einer lokalen Datei, nicht im Repository oder
als Klartext im Befehl.
**ConfigMaps sind für Geheimnisse nicht geeignet:** Wer sie lesen darf, kann
den Token lesen. Sicherer ist ein vorhandenes Kubernetes-**Secret**
`comfyui-huggingface` mit dem Schlüssel `HF_TOKEN`; dieses hat Vorrang vor
der ConfigMap. Der Token wird ausschließlich dem Download-Init-Container
bereitgestellt. Nach einer Änderung des Tokens das Deploy-Skript erneut starten,
damit der Container neu erstellt wird.

Optional kann die Registry-Adresse für die Kubernetes-Nodes und der Node-Name
angegeben werden. Standard ist `192.168.188.8:5000` und der lokale Hostname;
zum Pushen wird standardmäßig `127.0.0.1:5000` verwendet:

```bash
PUSH_REGISTRY=127.0.0.1:5000 ./deploy.sh 192.168.188.8:5000 mein-gpu-node
```

Das Skript muss auf diesem Node laufen. Eine bereits anderweitig belegte GPU
wird nicht freigegeben oder fremde Deployments verändert; der ComfyUI-Pod
bleibt dann gegebenenfalls `Pending`. Existierende Modell-Dateien werden
anhand der festen SHA-256-Prüfsummen geprüft und bei Abweichung **nicht**
überschrieben. Heruntergeladene Dateien werden erst nach erfolgreicher Prüfung
atomar bereitgestellt. Die Versionen und Prüfsummen stehen in
`deploy/models.json`; sie wechseln nicht automatisch.

Nach Erfolg ist die Oberfläche über `http://<node>:30863` erreichbar. Der erste
Admin-Zugang steht in `/mnt/data/ice-brain/images/data/bootstrap_credentials.txt` und
zusätzlich einmalig im WebUI-Log. Nach Anmeldung Passwort ändern und die Datei
löschen. Die WebUI benutzt HTTP ohne TLS; nur in einem vertrauenswürdigen Netz
betreiben bzw. über einen abgesicherten TLS-Reverse-Proxy bereitstellen.
ComfyUI und Ollama sind als interne Cluster-Services erreichbar und besitzen
keine eigene Authentifizierung; der Clusterzugang muss entsprechend geschützt
sein.

Modelle liegen unter `/mnt/data/ice-brain/shared/models/checkpoints`, das Ollama-Modell
unter `/mnt/data/ice-brain/shared/models/ollama`, Benutzer, Vorlagen und Galerie unter
`/mnt/data/ice-brain/images/data`. Sind dort bereits Mappings vorhanden, werden diese
nicht überschrieben oder automatisch ergänzt.

Bei Fehlern:

```bash
kubectl -n ice-brain get pods -o wide
kubectl -n ice-brain describe pods
kubectl -n ice-brain logs deployment/comfyui -c download-checkpoints
kubectl -n ice-brain logs deployment/comfyui -c comfyui
kubectl -n ice-brain logs deployment/ollama -c pull-model
```

Modellladen und GPU-Tests können lange dauern. `READY_TIMEOUT=240m` ist der
Standard für jedes Deployment. `SMOKE_TEST=0 ./deploy.sh` überspringt den
Bildtest ausdrücklich; danach ist die Bildgenerierung nicht geprüft.

---

## Voraussetzungen

- Lokales **Ollama** (Standard: `http://127.0.0.1:11434`)
- Lokales **ComfyUI** mit API (Standard: `http://127.0.0.1:8188`)
- Python 3.10+

## Setup (venv)

```bash
cd ice_brain/comfyui_webui
./setup_env.sh
source venv/bin/activate
```

## Anwendung starten

```bash
uvicorn main:app --host 127.0.0.1 --port 8080 --reload
```

Dann im Browser öffnen:

- `http://127.0.0.1:8080`

## Konfiguration per Umgebungsvariablen

```bash
export OLLAMA_BASE_URL="http://127.0.0.1:11434"
export COMFYUI_BASE_URL="http://127.0.0.1:8188"
export OLLAMA_CPU_THREADS=14
```

Die Übersetzungsanfragen dieser Weboberfläche fordern CPU-Betrieb mit
standardmäßig 14 Threads an. Andere Clients des Ollama-Dienstes sind davon
nicht betroffen.

---

## Benutzerverwaltung & Authentifizierung

### Erster Start (Bootstrap)

Wenn beim ersten Start noch **keine** `data/users.json` existiert, legt die App
automatisch einen Admin-Account an. Das generierte Passwort wird:

1. im Terminal ausgegeben (in deutlich sichtbarer Box)
2. in `data/bootstrap_credentials.txt` gespeichert

**Beispiel-Ausgabe beim ersten Start:**

```
============================================================
  FIRST START – admin account created
  username : admin
  credential : ...
  See <absoluter-pfad>/data/bootstrap_credentials.txt
  Delete that file after first login!
============================================================
```

> **Wichtig:** Lösche `data/bootstrap_credentials.txt` nach dem ersten
> Login. Lege anschließend einen eigenen Admin-Account an oder ändere das
> Passwort (manuell in `data/users.json` oder per Admin-UI im nächsten Release).

### Rollen

| Rolle   | Beschreibung |
|---------|-------------|
| `admin` | Vollzugriff: Benutzerverwaltung, Template-Freigabe, alle generieren |
| `user`  | Kann generieren und nur freigegebene Templates sehen |

### Passwort-Speicherung

Passwörter werden **niemals im Klartext gespeichert**.  
Es wird PBKDF2-HMAC-SHA256 mit 600.000 Iterationen und zufälligem Salt verwendet
(Python-Stdlib `hashlib` – keine extra Abhängigkeiten).

### Datei-Speicherort

```
comfyui_webui/
  data/
    users.json               ← Benutzer (wird beim ersten Start angelegt)
    bootstrap_credentials.txt ← Einmaliges Bootstrap-Passwort (löschen!)
    templates.json           ← Template-Registry
    templates/               ← Optional: JSON-Workflow-Dateien
```

Die Dateien in `data/` sind in `.gitignore` eingetragen – sie werden nicht
ins Repository commited.

### Admin-UI

Admins sehen nach dem Login einen zusätzlichen **⚙ Admin**-Tab mit:
- **Template-Verwaltung:** Templates entdecken, freigeben, deaktivieren, löschen
- **Benutzerverwaltung:** Neue Benutzer anlegen, Benutzer deaktivieren/aktivieren

---

## Template-Freigabe-System

### Konzept

1. Admins entdecken oder registrieren Workflow-Templates
2. Nach Test können Templates als **freigegeben** markiert werden
3. Nur freigegebene + aktive Templates sind für normale Benutzer sichtbar

### Template-Quellen

- **`local`**: Manuell in der Admin-UI eingetragen
- **`comfyui`**: Über „ComfyUI-Templates entdecken" von der ComfyUI-Instanz abgerufen
  (nutzt `/api/workflow_templates` falls von ComfyUI bereitgestellt)

### Template-JSON-Dateien

Workflow-Templates können als JSON-Dateien in `data/templates/` abgelegt werden.
Der `filename`-Eintrag im Template-Datensatz zeigt auf diese Datei (relativ zu
`data/templates/`).

> **Wichtig:** Die App benötigt **keine** feste Node-ID-Konvention mehr.  
> Benötigt wird ein ComfyUI-Export im **API-Format**. Das grafische
> Workflow-JSON ist dafür nicht geeignet. Die Analyse erkennt bekannte Rollen,
> prüft aber nicht, ob alle Modelle und Custom Nodes tatsächlich verfügbar sind.

---

## Workflow-Analyse und Validierung

### Was wird analysiert?

Beim Hochladen oder Entdecken einer Template-Datei analysiert die App den
Workflow-Graphen automatisch (Modul `workflow_analyzer.py`) und erkennt:

| Rolle | Erkannte Knotentypen |
|-------|----------------------|
| **Sampler** | `KSampler`, `KSamplerAdvanced` |
| **Checkpoint-Loader** | `CheckpointLoaderSimple`, `CheckpointLoader` |
| **UNet-Loader** | `UNETLoader`, `DiffusionModelLoader` |
| **Positiver Prompt** | `CLIPTextEncode`-Knoten im positiven Conditioning-Pfad |
| **Negativer Prompt** | `CLIPTextEncode` oder `ConditioningZeroOut` im negativen Pfad |
| **Latent-Quelle** | `EmptyLatentImage`, `EmptySD3LatentImage`, u. a. |
| **Decoder** | `VAEDecode`, `VAEDecodeTiled` |
| **Output** | `SaveImage`, `PreviewImage` |
| **img2img-Pfade** | `VAEEncode`, `LoadImage` (für zukünftige Unterstützung) |

### Analyse-Ergebnis in der Admin-UI

In der Template-Tabelle zeigt die Spalte **Analyse**:

- **✓ OK** – Workflow ist vollständig verwendbar, keine Warnungen
- **⚠ N Warnung(en)** – verwendbar, aber z. B. mehrdeutiger Sampler, mehrere CLIP-Knoten
- **✗ Nicht verwendbar** – kein Sampler gefunden, Parse-Fehler, o. ä.

Der Tooltip beim Hover zeigt Details zu Warnungen, Fehlern, Sampler- und Loader-Anzahl.

Mit dem **⟳**-Button wird die Analyse für ein bestehendes Template neu ausgeführt
(`GET /api/admin/templates/{name}/analysis`).

### Unterstützte Workflow-Typen

| Workflow-Typ | Unterstützt | Hinweise |
|---|---|---|
| Standard SD 1.x/2.x/XL | ✓ | CheckpointLoaderSimple + KSampler |
| FLUX / UNet-basiert | ✓ | UNETLoader/DiffusionModelLoader erkannt |
| Dual-CLIP (FLUX) | ✓ | Beide CLIPTextEncode-Knoten werden befüllt |
| `ConditioningZeroOut` negativ | ✓ | Negativ-Prompt wird nicht überschrieben |
| Mehrstufige Sampler-Pipelines | ⚠ | Ausgabe-Sampler (→ VAEDecode) wird bevorzugt |
| img2img / Inpainting | ⚠ | Strukturen erkannt, aber Parameter noch nicht vollständig injizierbar |
| Komplexe Conditioning-Graphen | ⚠ | Warnung wenn kein CLIPTextEncode erreichbar |

### Ausführungsverhalten bei importierten Templates

- Importierte Workflow-JSONs werden jetzt **strukturtreu** ausgeführt:
  - Die Pipeline-Struktur (Loader, Wrapper wie `ModelSamplingAuraFlow`, CLIP-/VAE-Ketten) bleibt unverändert.
  - Prompt-Injektion erfolgt nur auf den vom Graph-Analyzer erkannten positiven/negativen Pfaden.
- Für importierte Templates werden Sampler-/Latent-Defaults aus dem Template standardmäßig beibehalten.
  WebUI-Werte werden nur dann in diese Felder geschrieben, wenn sie explizit vom WebUI-Standard abweichen
  (z. B. geänderte Steps statt Default 30).
- Der Seed wird weiterhin pro Lauf gesetzt (fester Seed oder zufällig bei `-1`).
- Bei nicht eindeutigem positiven Prompt-Ziel wird die Generierung mit einem klaren Fehler abgebrochen
  statt stillschweigend den falschen Knoten zu überschreiben.

### Workflow-Aware Defaults & Warnungen (Erweitert-Tab)

Die WebUI zeigt im **Erweitert-Tab** automatisch an, welche Werte direkt aus dem
importierten Workflow-Template stammen, und warnt, wenn die aktuellen Einstellungen
davon abweichen:

- **Grüner Hinweis** unter einem Feld (z. B. `✓ Template-Standard: euler`): Der aktuell
  eingestellte Wert stimmt mit dem Workflow-Original überein – gute Voraussetzungen für
  korrekte Ergebnisse.
- **Gelber Hinweis** unter einem Feld (z. B. `⚠ Template-Standard: euler (aktuell: dpmpp_2m)`):
  Der aktuelle Wert weicht vom Template-Standard ab. Dies kann bei spezialisierten Workflows
  (z. B. AuraFlow, FLUX Turbo) zu schlechten oder falschen Ergebnissen führen.
- **Abweichungs-Warnung** oben im Erweitert-Tab: Zusammenfassung aller abweichenden Felder.
- Grüne Infoleiste: Zeigt alle Template-Standard-Werte auf einen Blick.

Diese Anzeige ist für importierte Templates aktiv. Beim eingebauten Standard-Template
werden keine Template-Warnungen angezeigt.

Im Admin-Bereich (Mapping-Formular) werden die aus dem Workflow extrahierten Standards
ebenfalls angezeigt, wenn ein Template ausgewählt wird – als Hilfestellung beim Anlegen
von Mappings.

**Extrahierte Felder**: `steps`, `cfg`, `sampler_name`, `scheduler`, `width`, `height`,
`batch_size`, `model_name` – für KSampler-, KSamplerAdvanced- und SamplerCustomAdvanced-
Workflows (inklusive FLUX-Stil-Pipelines mit BasicScheduler/KSamplerSelect/CFGGuider).

### Bekannte Einschränkungen

- **img2img**: Der Analyse-Code erkennt `VAEEncode`- und `LoadImage`-Pfade und meldet
  sie als „möglicher img2img-Workflow". Die tatsächliche Bildübergabe ist noch
  **nicht implementiert** – die Architektur ist jedoch darauf vorbereitet.
- Sehr ungewöhnliche Node-Typen für Sampler oder Loader (custom nodes) werden
  unter Umständen nicht erkannt.
- Bei Workflows mit mehr als einem Sampler wählt die WebUI den Sampler,
  dessen Ausgabe direkt in einen `VAEDecode`-Knoten fließt. Ist das nicht
  eindeutig, wird der erste gefundene Sampler verwendet (mit Warnung).

### Logging

Jede Generierungsanfrage wird in `data/generation.log` protokolliert (rotierend,
max. 10 MB, 5 Backups):

```
2024-01-15 12:00:00.123 | INFO | REQUEST id=a1b2c3d4 template='default' checkpoint='v1-5.safetensors' ...
2024-01-15 12:00:00.456 | INFO | ANALYSIS id=a1b2c3d4 usable=True sampler='5' model_type=checkpoint ...
2024-01-15 12:00:01.789 | DEBUG | SET_POSITIVE id=a1b2c3d4 clip_node='2' text='a futuristic cityscape...'
2024-01-15 12:00:01.791 | INFO | QUEUED id=a1b2c3d4 prompt_id=abc-123-...
```

Protokollierte Ereignisse:
- `REQUEST` – eingehende Generierungsparameter
- `TRANSLATED` – übersetzte Prompts
- `TEMPLATE` – gewähltes Template
- `ANALYSIS` – Graph-Analyse-Ergebnis (Rollen, Warnungen)
- `OVERRIDE_POLICY` – Modus für Mutationen (`full` bei Default-Template, sonst `preserve_imported`)
- `SET_POSITIVE` / `SET_NEGATIVE` / `SET_SAMPLER` / `SET_LATENT` / `SET_MODEL` – Mutationen
- `QUEUED` – erfolgreiche Übergabe an ComfyUI
- `COMFYUI_REJECT` / `COMFYUI_UNREACHABLE` – ComfyUI-Fehler

---

## Vorbereitung für Image2Image

Die Architektur ist für spätere img2img-Unterstützung vorbereitet:

- `workflow_analyzer.py` erkennt bereits `VAEEncode`, `LoadImage` und
  `VAEEncodeTiled`-Knoten und setzt `is_potentially_img2img = True`
- Das Analyse-Ergebnis wird in den Template-Metadaten gespeichert
- Der API-Endpunkt `GET /api/admin/templates/{name}/analysis` liefert vollständige
  Graph-Metadaten, die für eine spätere img2img-Implementierung genutzt werden können
- Zukünftig: `GenerateRequest` um `init_image`-Feld erweitern, `_build_workflow()`
  erkennt `primary_latent_id` bereits als `VAEEncode`-Quelle und kann dort das
  Eingabebild übergeben

---

## HTTPS-Empfehlung

### Warum kein automatisches HTTPS in der App?

Für eine **lokale, selbst gehostete** Anwendung empfehlen wir **keinen
eingebauten HTTPS-Terminator** direkt in der FastAPI-App, da:

- Selbstsignierte Zertifikate im Browser Warnungen erzeugen
- Zertifikatserneuerung (Let's Encrypt) von außen erreichbar sein muss
- Ein Reverse Proxy flexibler und sicherer ist

### Empfohlener Ansatz: Nginx oder Caddy als Reverse Proxy

**Option A – Caddy (einfachstes HTTPS mit automatischem Zertifikat):**

```bash
# Caddyfile
yourdomain.local {
    reverse_proxy 127.0.0.1:8080
}
```

Caddy übernimmt automatisch HTTPS, falls die Domain öffentlich erreichbar ist.

**Option B – nginx mit selbstsigniertem Zertifikat für reines LAN:**

```bash
# Zertifikat erzeugen
openssl req -x509 -newkey rsa:4096 -keyout key.pem -out cert.pem \
  -days 365 -nodes -subj "/CN=localhost"

# nginx.conf (Auszug)
server {
    listen 443 ssl;
    ssl_certificate     /path/to/cert.pem;
    ssl_certificate_key /path/to/key.pem;
    location / {
        proxy_pass http://127.0.0.1:8080;
        proxy_set_header Upgrade $http_upgrade;
        proxy_set_header Connection "upgrade";
    }
}
```

**Option C – uvicorn mit SSL direkt (für schnelle Tests):**

```bash
openssl req -x509 -newkey rsa:4096 -keyout key.pem -out cert.pem \
  -days 365 -nodes -subj "/CN=localhost"

uvicorn main:app --host 0.0.0.0 --port 8443 \
  --ssl-keyfile key.pem --ssl-certfile cert.pem
```

> Hinweis: Bei selbstsignierten Zertifikaten zeigt der Browser eine
> Sicherheitswarnung. Diese kannst du für lokale Entwicklung akzeptieren.
> Für Produktionsbetrieb im LAN empfehlen wir Option A oder B.

---

## Funktionen

- Eingabefeld für deutschen Prompt
- Eingabefeld für Negative Prompt
- Ollama-Modell auswählbar/eingebbar
- Verfügbare Ollama-Modelle abrufen
- Bildparameter einstellbar: Steps, CFG, Seed, Width, Height, Sampler, Scheduler, Anzahl Bilder
- ComfyUI-Checkpoint auswählbar/eingebbar
- **Workflow-Template auswählbar** (nur freigegebene Templates für normale Benutzer)
- Anzeige des übersetzten Prompts vor der Generierung
- Text in Anführungszeichen wie `"Hallo Welt"` bleibt bei der Übersetzung als exakter sichtbarer Schriftzug erhalten
- Anzeige der generierten Bilder in der UI
- **Login-/Logout-Funktion**
- **Admin-Panel:** Template-Freigabe + Benutzerverwaltung

## Hinweise zu ComfyUI-Integrationspunkten

Die App nutzt bewusst einfache, robuste Standard-Endpunkte:

- Prompt senden: `POST /prompt`
- History abrufen: `GET /history/{prompt_id}`
- Bild abrufen: `GET /view`
- Checkpoints bevorzugt über `GET /object_info/CheckpointLoaderSimple`
- Fallback für Checkpoints: `GET /models` (falls verfügbar)
- Template-Entdeckung: `GET /api/workflow_templates` (falls von ComfyUI bereitgestellt)

## Workflow-Template

Die App verwendet ein einfaches internes Standard-Workflow-Template mit diesen Knoten:

- `CheckpointLoaderSimple`
- `CLIPTextEncode` (positiv/negativ)
- `EmptyLatentImage`
- `KSampler`
- `VAEDecode`
- `SaveImage`

Wenn dein ComfyUI-Setup andere Knoten/Parameter benötigt, passe `workflow_template.json` an.  
Die App lädt dieses JSON automatisch (Fallback ist das interne Default-Template in `main.py`).

---

## Ollama-Prozess auf bestimmte Geräte begrenzen

Die Weboberfläche fordert für ihre Anfragen CPU-Betrieb an. Falls auch andere
Clients denselben Ollama-Prozess nutzen, kannst du dessen sichtbare GPUs mit
`CUDA_VISIBLE_DEVICES` begrenzen.

### GPU-Index herausfinden

```bash
# nvidia-smi zeigt alle GPUs mit Index 0, 1, 2, …
nvidia-smi -L
```

Beispielausgabe:
```
GPU 0: NVIDIA GeForce RTX 3090 (UUID: …)
GPU 1: NVIDIA Tesla P100 (UUID: …)
```

### Ollama auf GPU 1 begrenzen

```bash
CUDA_VISIBLE_DEVICES=1 ollama serve
```

Oder dauerhaft als systemd-Service-Override:

```bash
sudo systemctl edit ollama
```

Inhalt (anpassen):
```ini
[Service]
Environment="CUDA_VISIBLE_DEVICES=1"
```

Dann neu starten:

```bash
sudo systemctl daemon-reload
sudo systemctl restart ollama
```

### Mehrere GPUs zulassen (z. B. 0 und 2)

```bash
CUDA_VISIBLE_DEVICES=0,2 ollama serve
```

### GPU vollständig deaktivieren (CPU-only)

```bash
CUDA_VISIBLE_DEVICES="" ollama serve
```

> **Hinweis:** Die Umgebungsvariable muss gesetzt sein, **bevor** Ollama startet.
> Wird sie nachträglich geändert, muss Ollama neugestartet werden.
