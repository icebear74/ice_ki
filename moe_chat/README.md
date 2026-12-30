# MoE-Chat für die Tesla P100

Eigenständiger Chat mit der integrierten Weboberfläche von llama.cpp und
`Qwen3-30B-A3B` in Q4_K_M: 30,5 Milliarden Parameter insgesamt, davon rund
3,3 Milliarden pro Token aktiv. Das offizielle GGUF ist etwa 18,6 GB groß.
Das Image baut llama.cpp für CUDA 12.8 und die P100 (`sm_60`); CUDA und GCC
des Hosts werden zum Bauen nicht verwendet. Der installierte NVIDIA-Treiber
muss CUDA 12.8 unterstützen.

Die ersten 32 der 48 MoE-Schichten behalten ihre Experten im RAM. Die übrigen
Schichten werden für die GPU vorgesehen. Das ist eine Startkonfiguration,
keine garantierte VRAM-Grenze: Kontext, CUDA-Puffer und andere Anwendungen
benötigen ebenfalls Speicher. Bei Speichermangel mehr Experten auf die CPU
legen (`--n-cpu-moe` bis höchstens 48), den Kontext reduzieren oder andere
GPU-Anwendungen beenden. Im Pod-Log prüfen, wie die Gewichte tatsächlich
verteilt wurden. Die Geschwindigkeit und Übersetzungsqualität müssen auf dem
Zielsystem gemessen werden.

## Voraussetzungen

- Ein k3s-Node mit NVIDIA Device Plugin, RuntimeClass `nvidia`, P100 und
  ausreichend freiem RAM und VRAM. Eine GPU-Ressource wird exklusiv angefordert;
  das andere GPU-Deployment vorher bei Bedarf selbst anhalten.
- Docker, `kubectl`, `curl` und `findmnt` auf **diesem Node**; Docker-Daemon läuft.
- Eine bestehende Registry, die für Docker und k3s erreichbar ist; gegebenenfalls
  muss die HTTP-Registry in k3s/containerd konfiguriert sein.
- `/mnt/data` ist als Dateisystem eingehängt und bietet mindestens 30 GB frei.
  Es wird kein Longhorn und kein PVC benötigt.
- Internetzugang beim Image-Build und beim ersten Modellstart. Der Build benötigt
  zusätzlichen lokalen Docker-Speicher, insbesondere für CUDA- und Node-Images.

Das Skript legt ausschließlich `/mnt/data/moe-chat` für UID/GID 10001 an. Falls
das Verzeichnis bereits existiert, werden seine Berechtigungen **nicht**
verändert; es muss dem Container gehören und beschreibbar sein. Der Modellcache
bleibt bei Pod-Neustarts und beim Löschen des Deployments erhalten.

## Bauen und deployen

Auf dem Ziel-Node im Repository:

```bash
cd moe_chat
./deploy.sh 192.168.1.20:5000 ice-nas
```

Das erste Argument ist die Registry-Adresse aus Sicht von k3s, das zweite
der Wert des Node-Labels `kubernetes.io/hostname`. Es muss dem kurzen Hostnamen
des Rechners entsprechen, auf dem das Skript läuft. Standardmäßig pusht Docker
an `127.0.0.1:5000`; falls erforderlich:

```bash
PUSH_REGISTRY=192.168.1.20:5000 IMAGE_TAG=1.0 ./deploy.sh 192.168.1.20:5000 ice-nas
```

Das Skript prüft Registry, Node und Mount, erstellt bei Bedarf das Cache-Verzeichnis,
baut und pusht das Image, wendet Namespace, Deployment und Service an und wartet
auf den Rollout. Ein geändertes Image löst auch bei gleichem Tag einen Rollout
aus. Der erste Modellstart lädt die GGUF-Datei automatisch herunter;
die Startup-Probe erlaubt dafür bis zu zwei Stunden. Bei fehlgeschlagenem Rollout
bleibt das Deployment zur Diagnose bestehen:

```bash
kubectl -n moe-chat get pods
kubectl -n moe-chat describe pod -l app=moe-chat
kubectl -n moe-chat logs -f deployment/moe-chat
```

Wenn die GPU noch vom Übersetzer reserviert ist, bleibt der Pod gegebenenfalls
`Pending`. Das Skript stoppt oder verändert keine anderen Deployments.

## Oberfläche und API

Nach erfolgreichem Start: `http://<node-ip>:30862`. Die mitgelieferte
llama.cpp-Oberfläche bietet Chat und Streaming; außerdem ist die
OpenAI-kompatible API unter `/v1/chat/completions` verfügbar, Modellname
`qwen3-30b-a3b`. Modellparameter stehen unter `args` in `k8s/deploy.yaml`;
danach `deploy.sh` erneut ausführen.

Mit **Thinking: An/Aus** unter dem Eingabefeld lässt sich der Denkmodus für
die nächste Antwort umschalten. Standardmäßig ist er an. Die Einstellung gilt
für den jeweiligen Chat; bei einem neuen Chat wird die gespeicherte
Standardeinstellung der Oberfläche verwendet. Das Glühbirnenmenü daneben
bietet weiterhin die erweiterten Thinking-Einstellungen.

Die ConfigMap `moe-chat-ui-config` in `k8s/deploy.yaml` enthält unter
`ui-config.json` die vorbelegte `systemMessage`: Deutsch, sofern nicht anders
gewünscht, sowie sorgfältige Prüfung und ehrliche Angaben zu Tests. Sie lässt
sich dort ändern. `deploy.sh` übernimmt Änderungen und startet den Pod neu;
bei direkter Änderung der ConfigMap ist danach ein
`kubectl -n moe-chat rollout restart deployment/moe-chat` nötig.

Die Vorgabe wird beim ersten Besuch eines Browsers in dessen Einstellungen
übernommen und ist dort bearbeitbar. Bereits gespeicherte Einstellungen werden
nicht überschrieben: In diesem Fall den Text unter **Settings → System message**
einfügen oder die Einstellungen auf den Serverstandard zurücksetzen (dabei
werden auch andere Einstellungen zurückgesetzt). Neue Chats übernehmen die
Vorgabe; bestehende Chats behalten ihre eigene Systemnachricht. Direkte API-
Clients müssen ihre Systemnachricht selbst senden. Die Vorgabe garantiert
weder korrekte Antworten noch die tatsächliche Ausführung von Prüfungen.

Das Kontextfenster beträgt 32.768 Tokens für Eingabe, Gesprächsverlauf,
Thinking und Antwort zusammen. Ein volles Kontextfenster, ein explizites
Ausgabelimit oder ein Abbruch kann weiterhin unvollständige Antworten erzeugen.
Für kein festes Ausgabelimit in der Oberfläche „Max tokens“ auf Default bzw.
`-1` setzen; gespeicherte Einstellungen werden durch das Deployment nicht
überschrieben. Der größere Kontext benötigt mehr RAM und VRAM. Bei
Speichermangel im Pod-Log nachsehen und gegebenenfalls `--ctx-size` verkleinern
oder mit `--n-cpu-moe` mehr Experten auf der CPU belassen.

**Sicherheit:** Der NodePort und die API haben keine eingebaute Anmeldung oder
TLS-Konfiguration. Nur in einem vertrauenswürdigen, entsprechend abgesicherten
Netz freigeben, nicht direkt im Internet. Der Server verarbeitet nur Anfragen;
der Modell-Download kontaktiert Hugging Face. Die Übersetzer-Oberfläche wird
noch nicht angebunden oder ersetzt.

## Anhalten

```bash
kubectl -n moe-chat scale deployment/moe-chat --replicas=0
kubectl -n moe-chat scale deployment/moe-chat --replicas=1
```

Beim erneuten Ausführen des Deploy-Skripts wird `replicas: 1` wieder angewandt.
Das Modell bleibt auf dem Host erhalten.

## Tests

```bash
python3 -m unittest discover -s moe_chat/tests
```

Die Tests simulieren Docker und Kubernetes; sie ersetzen keinen Build- und
Inference-Test auf dem Ziel-Node.

Der Browser-Test `tests/thinking-toggle.svelte.test.ts` läuft im llama.cpp-
Quellbaum der im Dockerfile festgelegten Revision: Dort die UI-Anpassung wie
im Dockerfile übernehmen, den Test nach `ui/apps/chat/tests/client/` kopieren
und nach Installation der UI-Abhängigkeiten und von Chromium im Verzeichnis
`ui/apps/chat` mit `npm run test:client -- --run tests/client/thinking-toggle.svelte.test.ts`
ausführen.
