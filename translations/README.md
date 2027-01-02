# Lokale Übersetzungen

Eigenständige Weboberfläche für lokale Deutsch↔Englisch-Übersetzungen mit
Tencent Hy-MT2-7B. Das Modell wird beim ersten Start aus Hugging Face geladen,
danach im persistenten Cache wiederverwendet. Auf CUDA wird es standardmäßig
in 4-Bit quantisiert geladen; alternativ gibt es FP16 ohne Quantisierung und
Q8 als GGUF mit llama.cpp. Ohne CUDA läuft die 4-Bit-Variante auf der CPU in FP32
(deutlich langsamer); FP16 und Q8 benötigen CUDA.

## Kubernetes / k3s

Voraussetzung ist ein Kubernetes-Cluster mit NVIDIA Device Plugin und einer
`nvidia` RuntimeClass. Das Deployment fordert eine GPU an und verwendet die
Tesla P100, sofern sie dem Cluster als `nvidia.com/gpu` zur Verfügung steht.
Der Modellcache liegt auf dem Kubernetes-Node unter `/mnt/data/ice-brain/translation`
und wird als `hostPath` in den Container gemountet. Führe das Buildskript auf
diesem Node aus, damit der Pfad dort angelegt wird. Bei mehreren Nodes muss
der Pod auf den Node mit diesem lokalen Pfad festgelegt werden.

1. Stelle eine Registry bereit, die vom Build-Rechner und den Kubernetes-Nodes
   erreichbar ist.
2. Baue und pushe beide Images; das Skript erzeugt drei alternative Manifeste.
   Der Q8-Build kompiliert llama.cpp für CUDA 12 und die P100 (sm_60) und
   kann daher länger dauern:

   ```bash
   cd translations
   ./build-and-push.sh 192.168.1.20:5000
   ```

   Das Skript legt `/mnt/data/ice-brain/translation` an und setzt bei neuen Verzeichnissen Owner/Gruppe auf
   `10001:10001` mit Schreibrechten für den App-Container (bei Bedarf über
   `sudo`). `PUSH_REGISTRY` setzt bei Bedarf die Push-Registry separat.
   `IMAGE_TAG` ändert den Image-Tag.
3. Wähle **eine** Variante und wende ihr Manifest an:

   ```bash
   # Standard: 4-Bit-Gewichte, FP16-Berechnung
   kubectl apply -f /tmp/translations-deploy.yaml
   # Alternative: unquantisierte FP16-Gewichte
   kubectl apply -f /tmp/translations-deploy-fp16.yaml
   # Alternative: Q8-GGUF mit llama.cpp
   kubectl apply -f /tmp/translations-deploy-q8.yaml
   # Für alle Varianten:
   kubectl -n translations rollout status deployment/translations
   ```

   Die drei `apply`-Befehle sind Alternativen, nicht gleichzeitig nötig.
   Sie aktualisieren dasselbe Deployment und denselben Service. Beim Wechsel
   wird der alte Pod beendet, bevor der neue startet (`Recreate`), damit eine
   einzelne GPU ausreicht. Währenddessen ist der Dienst nicht verfügbar.
   Bei einem selbst angegebenen Ausgabepfad wird `-fp16.yaml` beziehungsweise
   `-q8.yaml` an den Namen ohne abschließendes `.yaml` angehängt.

   Jedes erzeugte Manifest enthält Namespace, Deployment, Service und die
   initiale ConfigMap mit Übersetzungsprompts. Ein separates Anwenden der
   ConfigMap ist beim ersten Deployment nicht mehr nötig. Beim erneuten
   Anwenden werden die Prompts aus dem Manifest übernommen; Änderungen, die
   nur direkt im Cluster vorgenommen wurden, können dabei überschrieben werden.
4. Öffne `http://<k3s-node-ip>:30861`.

Der erste Start lädt die Modellgewichte nach `/mnt/data/ice-brain/translation` und kann
einige Minuten dauern. Der Startup-Probe wartet bis zu 30 Minuten auf das
geladene Modell. Weitere Starts verwenden den persistenten Cache.

Die FP16-Variante benötigt erheblich mehr GPU-Speicher: Allein die Gewichte
belegen bei etwa 7 Milliarden Parametern grob 14 GB; Kontext, Ausgabe und
Laufzeit benötigen zusätzlich VRAM. Ob das auf der P100 mit 16 GB für den
gewählten Text passt, muss gemessen werden. Ein CUDA-Speicherfehler wird
angezeigt; es gibt keinen automatischen Wechsel auf CPU oder 4-Bit. Bei
Speichermangel lässt sich die Abschnittslänge verkleinern oder das 4-Bit-
Manifest wieder anwenden. Für einen fairen Geschwindigkeitsvergleich verwende
denselben Text, dieselbe Abschnittslänge und keine weiteren GPU-Anwendungen.

Q8 verwendet `unsloth/Hy-MT2-7B-GGUF` und lädt beim ersten Start zusätzlich
die rund 8 GB große Datei `Hy-MT2-7B-Q8_0.gguf` in den gleichen Host-Cache.
Hinzu kommen GPU-Speicher für Kontext und Laufzeit; wie viel für Plex frei
bleibt und wie schnell die Übersetzung ist, muss auf der P100 gemessen
werden. Q8 benötigt CUDA und einen kompatiblen NVIDIA-Treiber; es weicht bei
Fehlern nicht automatisch auf CPU oder 4-Bit aus.

Für Q8 sind standardmäßig **8192 Kontext-Tokens insgesamt** für Eingabe und
Ausgabe reserviert, davon höchstens 4096 Ausgabe-Tokens. Das sind keine
Zeichen. Bei Erreichen der Kontext- oder Ausgabegrenze wird gewarnt; wähle
eine kleinere Abschnittslänge. `Q8_CONTEXT_TOKENS` kann im Q8-Deployment
angepasst werden, ein größerer Wert benötigt aber mehr VRAM. Die angezeigte
Tokenrate bei Q8 ist wegen Streaming und Tokenzusammenfassung näherungsweise.

### CPU-Nutzung

Das Deployment erlaubt dem Container bis zu 28 logische CPUs; die
CPU-Anforderung bleibt bei 2. OpenMP und MKL sind über `OMP_NUM_THREADS`
und `MKL_NUM_THREADS` auf jeweils 14 Threads eingestellt. Die Werte lassen
sich im Deployment anpassen und reservieren keine physischen Kerne.
Ob zusätzliche Threads die Übersetzung beschleunigen, hängt von den
CPU-Arbeiten, der GPU und der Speicherauslastung ab; 14 Threads bedeuten
nicht, dass immer 14 Kerne ausgelastet werden.

### Modellstart prüfen

`503` bei `/health/ready` bedeutet, dass das Modell noch nicht bereit ist.
Beim ersten Start kann der Download der Modellgewichte länger dauern. Die
Container-Logs zeigen die einzelnen Ladephasen und mögliche Fehler:

```bash
kubectl -n translations logs -f deployment/translations -c translations
```

Auch während der Pod noch nicht bereit ist, lässt sich der Status über einen
Port-Forward zum **Pod** abrufen (in einem zweiten Terminal):

```bash
kubectl -n translations port-forward pod/<pod-name> 18080:8080
curl http://127.0.0.1:18080/api/status
```

`state` ist `loading`, `ready` oder `error`; `phase` zeigt, ob Bibliotheken,
Tokenizer oder Modell geladen werden, `precision` die gewählte Variante.
Bei `error` enthält `error` die
Fehlermeldung. Die Dateigröße unter `/mnt/data/ice-brain/translation/huggingface`
kann während des Downloads wachsen. Nach 30 Minuten ohne erfolgreichen Start
startet Kubernetes den Container wegen der Startup-Probe neu.

## Systemprompts

Falls ein bereits gestarteter Pod wegen `configmap "translations-prompts" not
found` wartet, lege die initiale ConfigMap ohne erneuten Image-Build an:

```bash
kubectl apply -f k8s/prompts-configmap.yaml
```

Der Pod setzt den Start anschließend automatisch fort.

Die verfügbaren Prompts werden zentral in `k8s/prompts-configmap.yaml`
verwaltet. Bearbeite den JSON-Array-Eintrag, wobei jeder Prompt eine eindeutige
`id`, einen sichtbaren `name` und den Prompttext `prompt` benötigt. Danach:

```bash
kubectl apply -f k8s/prompts-configmap.yaml
```

Das Deployment mountet die ConfigMap als Verzeichnis (nicht als `subPath`).
Kubernetes aktualisiert das projizierte Volume automatisch; die API liest die
Datei bei jeder Anfrage neu und die Weboberfläche aktualisiert die Auswahl
automatisch. Die ConfigMap-Änderung wird typischerweise innerhalb etwa einer
Minute sichtbar. Für ungültige JSON- oder Prompt-Daten meldet die API einen
Fehler, statt still auf alte Prompts zurückzufallen.

## Lokal starten

Zum Entwickeln benötigt die Umgebung Python 3.11+, PyTorch mit CUDA-Unterstützung
für die P100 sowie die Pakete aus `requirements.txt`:

```bash
cd translations
pip install -r requirements.txt
PROMPTS_FILE="$PWD/config/prompts.json" uvicorn app:app --host 127.0.0.1 --port 8080
```

Mit `MODEL_PRECISION=fp16` wird auch lokal die FP16-Variante gewählt; ohne
diese Einstellung gilt `4bit`.

Das erste Laden erfordert Internetzugriff auf Hugging Face. Die Weboberfläche
steht unter `http://127.0.0.1:8080`.

## Hinweise

- Die Quelle kann auf Deutsch, Englisch oder automatische Erkennung gesetzt
  werden; das Ziel ist Deutsch oder Englisch.
- Lange Texte bis 100.000 Zeichen werden in Abschnitte geteilt und nacheinander
  übersetzt, damit der Kontextspeicher der P100 nicht durch ein einzelnes sehr
  langes Dokument belegt wird. Die Oberfläche zeigt den Fortschritt nach jedem
  fertig übersetzten Abschnitt und gibt Teilergebnisse sofort aus. Der Balken
  zählt Abschnitte, nicht Tokens oder die verbleibende Zeit. Ein Reverse Proxy
  muss Streaming-Antworten ohne Pufferung weiterleiten.
- Während der Generierung erscheinen Textstücke des aktuellen Abschnitts
  fortlaufend; das endgültige Ergebnis ersetzt diese Vorschau. Die beiden
  Textfelder scrollen relativ zum bereits übersetzten Quelltext, sobald beide
  scrollbaren Inhalt haben. Während eines Abschnitts wird dessen Länge
  geschätzt; das ist keine exakte Satz- oder Absatzzuordnung.
  Mit **Live folgen** scrollt die Ausgabe während der Generierung automatisch
  zum neuesten Text und das Original zur geschätzten zugehörigen Position;
  der Scrollschritt ist wählbar. Im Original sind fertig übersetzte Abschnitte
  grün, der Fortschritt innerhalb des laufenden Abschnitts hellgrün geschätzt.
  Die Prozentanzeige nutzt dort ebenfalls nur eine grobe Schätzung anhand der
  Ausgabelänge und berücksichtigt das Längenverhältnis abgeschlossener
  Abschnitte. Sie ist keine Wortzuordnung und kann beim Abschnittsabschluss
  korrigiert werden. Über **Bearbeiten** kann der Originaltext nach der
  Übersetzung wieder bearbeitet werden.
  Ist die Option aus, bleibt die Leseposition erhalten; manuelles Scrollen
  synchronisiert die Ansichten weiterhin. Eine manuelle Interaktion mit
  einem Textfeld schaltet Live-Follow aus, damit man in Ruhe lesen kann;
  über die Checkbox kann es wieder aktiviert werden.
- Die Abschnittslänge ist zwischen 4.000, 8.000 und 12.000 Zeichen wählbar.
  Größere Abschnitte benötigen mehr VRAM und sind nicht immer schneller. Wird
  das Ausgabelimit von 4.096 Tokens ohne End-Token erreicht, warnt die App
  vor einer möglicherweise unvollständigen Übersetzung; wähle dann eine
  kleinere Abschnittslänge und übersetze erneut. Für einen Vergleich der
  Abschnittslängen zeigt die Oberfläche die durchschnittlichen Ausgabe-Tokens
  pro Sekunde, einschließlich Tokenisierung, Generierung und Dekodierung,
  aber ohne Wartezeit auf andere Anfragen. Die Aufteilung bevorzugt Absätze
  und Sätze, vermeidet dabei aber sehr kurze Abschnitte an frühen Absatzgrenzen.
- Der Button **Abbrechen** stoppt die Generierung kooperativ, sobald der
  aktuelle Modellschritt endet. Bereits fertig übersetzte Abschnitte bleiben
  sichtbar; der gerade bearbeitete Abschnitt wird verworfen.
- Die Systemprompts definieren Stiloptionen wie originalgetreu, technisch oder
  möglichst nah am Wortlaut. Fachbegriffe und Ton lassen sich damit gezielt
  erhalten.
- Das Modell wird mit `trust_remote_code=True` von Hugging Face geladen. Der
  Model-Repository-Code wird bei 4-Bit und FP16 daher beim Laden ausgeführt.
  Q8 verwendet stattdessen eine GGUF-Datei ohne Hugging-Face-Modellcode.

## Tests

```bash
cd translations
python -m unittest discover -s tests
```
