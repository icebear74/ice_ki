# MoE-Chat mit ice_brain für die Tesla P100

> Das gemeinsame Setup liegt in `../deploy.sh`; Modelle werden im Menü
> vorgeladen. Direkte Deployments mit NodePort bleiben separate Einstiege
> und sind nicht die zentrale Modulanbindung.

## Integrierte Version starten

Diese Variante verbindet die ice_brain-Oberfläche, benutzergetrennte
Erinnerungen und Recherche mit dem MoE. Der Modellserver und ice_brain laufen
im selben Pod; nur ice_brain ist über Port 30862 erreichbar. Der Modellserver
lauscht ausschließlich auf `127.0.0.1` im Pod. Das MoE beantwortet Chats;
Embeddings laufen auf der CPU. Das kleine Modell `Qwen/Qwen2.5-0.5B-Instruct`
übernimmt Klassifizierung, Erinnerungsextraktion und Hintergrundjobs auf der
GPU in FP16. MoE, Hintergrundmodell und Embeddings werden zuerst im Menü
vorgeladen; der integrierte Brain verwendet den lokalen Hugging-Face-Cache
ohne Netzwerkzugriff. Das kleine Modell und
das MoE teilen sich dieselbe Tesla; NVIDIA-GPU-Time-Slicing muss dafür mindestens
zwei `nvidia.com/gpu`-Shares auf dem Node anbieten. Time-Slicing teilt die GPU
zeitlich, nicht den VRAM: der Speicherverbrauch beider Modelle und von Plex
addiert sich weiterhin. Der Brain-Container nutzt standardmäßig vier CPU-Threads
und fordert vier CPUs an. Der Modellcontainer fordert zusätzlich zwei CPUs an
und kann zeitweise weitere nutzen. Solange das kleine Modell lädt oder nicht
verfügbar ist, fallen seine Hintergrundfunktionen aus; fehlgeschlagene
Ladevorgänge werden alle fünf Minuten erneut versucht.

Voraussetzungen sind ein **x86-64**-Node mit P100, k3s und NVIDIA-Runtime wie
unten beschrieben, MariaDB **ab 11.7**, das Kommando `mariadb` oder `mysql`
und lokaler MariaDB-Rootzugriff auf dem Node. Docker und k3s müssen die Registry
erreichen. MariaDB muss auf der für den Pod erreichbaren Node-IP an Port 3306
lauschen; `bind-address` und Firewall gegebenenfalls selbst anpassen. Das
Skript verändert die MariaDB-Serverkonfiguration nicht. Zusätzlich zum
Modellcache benötigt `/mnt/data` Platz für den CPU-Embedding-Cache und die
Container-Images. Die ersten Downloads benötigen Internet.

Auf dem Ziel-Node im Repository ausführen:

```bash
cd ice_brain/moe_chat
sudo ./deploy-brain.sh 192.168.188.8:5000 ice-nas
```

Das erste Argument ist die Registry-Adresse **aus Sicht des k3s-Nodes**, das
zweite sein `kubernetes.io/hostname`-Label. Standardmäßig pusht Docker an
`127.0.0.1:5000`; bei Bedarf können `PUSH_REGISTRY`, `IMAGE_TAG` und
`ICE_DB_HOST` mit `sudo env ...` gesetzt werden. `ICE_DB_HOST` ist die aus dem
Pod erreichbare MariaDB-Adresse und muss auch vom Node erreichbar sein.

Das Skript legt die separate Datenbank und den eingeschränkten DB-Benutzer
`ice_brain_moe_v1` an, erstellt das Kubernetes Secret
`ice-brain-credentials`, baut beide Images und wartet auf den Rollout.
Bestehende Datenbanken werden weder gelöscht noch migriert. Existiert die
neue Datenbank oder der Benutzer bereits ohne das Secret, bricht das Skript
ab, statt unbekannte Daten zu übernehmen oder Zugangsdaten zu überschreiben.
Bei erneutem Aufruf wird das vorhandene Secret wiederverwendet. Tabellen und
Benutzerkonten bleiben bei Pod-Neustarts erhalten; Sessions nicht.

Nach dem Start `http://<node-ip>:30862` öffnen. Der erste Login ist `admin`;
das Initialpasswort zeigt dieser Befehl auf dem Node:

```bash
kubectl -n ice-brain get secret ice-brain-credentials -o jsonpath='{.data.admin-password}' | base64 --decode; echo
```

Das Passwort anschließend in der Oberfläche ändern. Danach enthält das Secret
weiterhin das **ursprüngliche** Bootstrap-Passwort, nicht das neue Passwort.
Admins können weitere Konten über **Benutzer anlegen** erstellen; deren
Initialpasswort besteht aus 12 zufälligen, gut unterscheidbaren Buchstaben und
Ziffern ohne Sonderzeichen. Es wird einmal angezeigt und sollte anschließend
geändert werden. Selbst gewählte Passwörter benötigen mindestens acht Zeichen.
Thinking ist zunächst eingeschaltet und lässt sich pro Browser umstellen.
Über **Einstellungen** im ice_brain-Header kann eine zusätzliche
Systemnachricht hinterlegt werden. Sie gilt für neue Anfragen und wird pro
Benutzerkonto nur in diesem Browser gespeichert; die serverseitigen Vorgaben
bleiben aktiv. Zum Entfernen das Feld leeren und speichern.
Der angezeigte Denktext stammt vom Modell und belegt keine tatsächliche
Ausführung von Code oder Überprüfung von Fakten.
Standardmäßig werden Denktext und Antwort auf Deutsch angefordert. Angemeldete
Benutzer können mit `ich bevorzuge antworten in Englisch` eine andere Sprache
dauerhaft als persönliche Grundeinstellung speichern und durch denselben Satz
mit einer anderen Sprache ändern. Die Sprache wird bei jeder Modellantwort
berücksichtigt, auch wenn sie thematisch nicht zur Frage passt. Das Modell
kann die Vorgabe trotzdem missachten; feste Befehlsmeldungen bleiben Deutsch.

Über **Befehle** neben dem Chat-Eingabefeld lassen sich Hilfe, Statistik,
Recherche und Neuanalyse auswählen; Administratoren finden dort auch die
Anreicherung und Benutzerverwaltung. Der gewählte Befehl erscheint zunächst
im Eingabefeld. Thema, Zeitraum oder Analyse-ID bei Bedarf ergänzen und erst
mit **Senden** ausführen. Insbesondere wird eine Analyse nicht allein durch
die Auswahl im Menü angewendet.

Der sichtbare Chatverlauf wird beim Neuladen nicht wiederhergestellt.
Gesprächsprotokolle und erlernte Erinnerungen liegen in MariaDB und können
persönliche Daten enthalten; Datenbank und Backups entsprechend schützen.

Die Systemvorgabe steht in `k8s/brain.yaml` in der ConfigMap
`ice-brain-config` unter `system-prompt`. Nach Änderungen das Deploy-Skript
erneut ausführen. Modell- und Embedding-Caches liegen dauerhaft unter
`/mnt/data/ice-brain/shared/models/moe` beziehungsweise `/mnt/data/ice-brain/chat`.
Beim ersten Start können Modell- und Embedding-Downloads länger dauern:

```bash
kubectl -n ice-brain get pods
kubectl -n ice-brain logs -f deployment/moe-chat -c brain
kubectl -n ice-brain logs -f deployment/moe-chat -c server
```

### Hintergrundrecherche

Etwa alle fünf Minuten werden bis zu fünf passende persönliche Erinnerungen
recherchiert. Das kleine GPU-Modell schlägt kurze Begriffe aus der Erinnerung vor;
zu gefundenen Wikipedia-Artikeln wählt es bis zu drei tatsächlich verlinkte
Artikel für weiteres Hintergrundwissen. Das Ergebnis wird mit der Erinnerung
verknüpft und bei passenden späteren Gesprächen als **allgemeines**, quellen-
belegtes Wissen eingeblendet. Bestehende Erinnerungen werden ebenfalls einmal
berücksichtigt; geänderte Erinnerungen erneut. Die Auswahl ist modellabhängig
und kann unvollständig oder falsch sein, insbesondere bei medizinischen Themen.

**Datenschutz:** Die vorgeschlagenen Suchbegriffe werden an die deutsche
Wikipedia übertragen; auch Gesundheitsbegriffe können dabei sein. Der vollständige
Erinnerungstext wird nicht absichtlich als Anfrage gesendet, die automatische
Auswahl ist aber kein zuverlässiger Anonymisierungsfilter. Wikipedia sieht
außerdem die öffentliche IP-Adresse. Mit `background-research: "0"` in der
ConfigMap-Vorlage `k8s/brain.yaml` und erneutem Deploy lässt sich diese
Hintergrundrecherche abschalten.

Im Chat sind außerdem `informiere dich über Europa-Park` (bis zu vier Artikel,
eine Linkebene) und `informiere dich umfassend über Europa-Park` (bis zu neun
Artikel, zwei Linkebenen) möglich. Das Thema muss ein Wikipedia-Titel oder eine
Weiterleitung sein. Die Aufträge laufen unabhängig von der automatischen
Anreicherung und bleiben bei einem Neustart erhalten; `Statistik` zeigt
Erinnerungen, verknüpfte Quellen und die letzten fünf Aufträge mit Status.
„Umfassend“ bezeichnet diese begrenzte Recherche, keine vollständige Abdeckung.

### Erinnerungen erneut analysieren

`Analysiere komplett neu um das Gedächtnis neu aufzubauen` wertet alle
gespeicherten Nutzernachrichten aus, nicht nur einen begrenzten Zeitraum.
Antworten des Assistenten werden dabei nicht als Gesprächsbelege verwendet.
Dabei werden ausschließlich belegte neue persönliche Fakten vorgeschlagen;
der vorhandene Speicher wird weder gelöscht noch verändert. Vorschläge lassen
sich anschließend einzeln prüfen und übernehmen. `mit Hauptmodell` wählt das
Hauptmodell statt des kleinen Modells. Ergänze `mit Fortschritt`, um beim
Abfragen mit `Analyse Status <ID>` die bereits verarbeiteten Nachrichten zu
sehen. Das zeigt Statuszahlen und Prüfergebnisse, nicht den internen Denktext.
Eine Aussage wie „Ich trinke gerade einen Espresso“ ist eine vorübergehende
Aktivität und belegt für sich keine dauerhafte Vorliebe für Espresso. Diese
kurze Aktivität läuft nach einer Stunde ab. Mehrere ausdrücklich genannte
Fakten in einer Nachricht werden einzeln geprüft; Fragen an den Assistenten
gelten nicht als Aussagen über die Vorlieben des Benutzers.

`analysiere die letzten 2 Tage neu` startet standardmäßig eine Neuanalyse mit
dem kleinen GPU-Modell. Mit `analysiere die letzten 2 Tage neu mit Hauptmodell` lässt
sich stattdessen ausdrücklich das Hauptmodell verwenden (auch `mit Hauptmodell
neu` ist gültig; 1–30 Tage, Ziffern verwenden). `Analyse Status` oder
`Analyse Status <ID>`
zeigt den Stand und alle Vorschläge mit Begründung sowie Gesprächszitat oder
Quellenauszug. Das kleine Modell schlägt gegebenenfalls das Entfernen oder Verfeinern
von Erinnerungen, neue persönliche Fakten und das Entfernen unpassender
Recherche-Verknüpfungen vor. Prüfe die Vorschläge:
Auch das kleine Modell kann etwas übersehen oder falsch interpretieren; das
Hauptmodell steht für eine erneute, leistungsfähigere Analyse zur Verfügung.
Ausdrückliche Hobbys können als dauerhaft korrigiert werden. Ein einmaliges
Erlebnis kann als vergangene Tatsache gespeichert werden, ohne daraus eine
Vorliebe oder Gewohnheit abzuleiten.
Ist eine Recherche-Verknüpfung nach zwei Versuchen nicht prüfbar, bleibt sie
unverändert und wird im Status als Hinweis ausgewiesen.

`Analyse anwenden <Analyse-ID> <Vorschlag-ID>` übernimmt nach Prüfung genau
einen Vorschlag. Alte Vorschauen sind nicht mehr anwendbar; bitte erneut
analysieren. Löschvorschläge sind nur Hinweise und können ausschließlich über
**Erinnerungen / Wiki** manuell umgesetzt werden. Ein fehlender Gesprächsbeleg
im ausgewählten Zeitraum beweist nicht, dass die Erinnerung falsch ist.
Im Webfrontend öffnet **Befehle → Vorschläge im Dialog prüfen** die letzte
Analyse; dort lassen sich Vorschläge einzeln übernehmen oder verwerfen.
Verwerfen entfernt nur den offenen Vorschlag aus der Vorschau und verändert
keine gespeicherte Erinnerung. Löschhinweise können von dort zur manuellen
Suche in **Erinnerungen / Wiki** weiterleiten.
Hat sich eine betroffene Erinnerung seit der Vorschau geändert,
wird der Vorschlag nicht übernommen und eine neue Analyse ist nötig. Grundregeln bleiben
und Zeitzoneneinstellungen geschützt. Bei geänderten oder gelöschten Erinnerungen werden deren Recherche-
Verknüpfungen ebenfalls entfernt.
Gesprächsprotokolle und gemeinsame Wikipedia-Quellen bleiben erhalten.
Die bestehende automatische Bereinigung läuft davon unabhängig weiter.

Geprüft werden eigene Nachrichten aus dem Zeitraum und alle eigenen bis zum
Analysestart vorhandenen Erinnerungen (auch ältere). Ohne gespeicherte Nachrichten schlägt der Auftrag fehl. Ein
Durchlauf ist auf 100 Nachrichten, 80 Erinnerungen, 100 Recherche-Verknüpfungen und 12.000 Zeichen
Nachrichtentext begrenzt; bei zu vielen Nachrichten einen kürzeren Zeitraum wählen,
bei zu vielen Erinnerungen zunächst die manuelle Verwaltung verwenden.
Jede Nachricht wird einzeln ausgewertet; viele Nachrichten oder Erinnerungen
erfordern viele Modellaufrufe und können dauern. Ohne verfügbares kleines Modell
explizit `neu mit Hauptmodell` angeben.

Ungültige Änderungsvorschläge werden als Hinweis angezeigt, statt stillschweigend
als „nichts zu bereinigen“ zu gelten. Keine Vorschläge ist keine Bestätigung der
Richtigkeit aller Erinnerungen: Die Analyse bleibt modell- und belegabhängig.

### Erinnerungen und Wiki-Wissen verwalten

Der Button **Erinnerungen / Wiki** öffnet eine durchsuchbare Liste mit bis zu 100
Einträgen pro Seite. Eigene Erinnerungen und Beziehungserinnerungen lassen sich
einzeln oder durch Mehrfachauswahl nach Bestätigung endgültig löschen.
Gesprächsprotokolle bleiben erhalten. Bei jeder Erinnerung können einzelne
Wiki-Verknüpfungen oder alle ihre Verknüpfungen entfernt werden; die Artikel und
Verknüpfungen anderer Erinnerungen bleiben bestehen.

Administratoren können unter **Globale Wiki-Artikel** ausgewählte Artikel samt
Textabschnitten endgültig für alle Benutzer löschen. Das entfernt auch sämtliche
Verknüpfungen zu diesen Artikeln. Hintergrundrecherche oder spätere Nachfragen
können Wissen erneut laden; Löschen ist keine dauerhafte Sperre für einen Artikel.

### Wetter und Wohnort

Für Wetter ohne expliziten Ortsnamen wird ein aktueller Standort, sonst bevorzugt
der gespeicherte Wohnort verwendet. Noch fehlende Koordinaten werden bei Bedarf
geocodiert und in `latitude` / `longitude` gespeichert. Auch ältere Wohnortangaben,
die fälschlich als `preference` gespeichert wurden, werden dabei berücksichtigt.
„In der Nähe von Duisburg“ wird nicht als exakter Standort Duisburg verwendet.
Bei fehlendem Ort, fehlgeschlagenem Geocoding oder nicht erreichbarem Wetterdienst
wird ein Fehlerhinweis geliefert, statt Wetter zu erfinden.

Bei normalen Sachfragen antwortet das Hauptmodell zuerst aus seinem Wissen und
sucht nicht mehr vorsorglich live in Wikipedia. Bei Unsicherheit kann es
Wikipedia gezielt nachschlagen; dieser Live-Treffer wird im Wikipedia-Cache
gespeichert. Aktuelle Websuchen (z. B. Preise oder Nachrichten) verwenden
weiterhin die Websuche; deren Ergebnisse werden nicht automatisch als
Wikipedia-Artikel in den Cache übernommen.

Das Hauptmodell erhält bei jeder normalen Chatantwort Datum und Uhrzeit mit
der Zeitzone des Browsers (ersatzweise der gespeicherten Zeitzone bzw.
Europe/Berlin). Bis zu 20 gespeicherte dauerhafte Ortsangaben werden unabhängig
vom Gesprächsthema übermittelt. Ein Wohnort erscheint dort, sobald die
modellabhängige Erinnerungsextraktion ihn als dauerhafte Ortsangabe gespeichert
hat; vorübergehende Aufenthalte und Arbeitsorte sind nicht automatisch Wohnorte.

**Sicherheit:** Die Oberfläche verlangt ein Passwort, bietet aber kein TLS.
Nur in einem vertrauenswürdigen, abgesicherten Netz verwenden; für Zugriff
über andere Netze TLS und eine Firewall konfigurieren und den NodePort
direkt gegen Umgehung schützen. Kubernetes-Secrets sind für entsprechend
berechtigte Clusterbenutzer lesbar. MariaDB-Zugang und Web-/Wikipedia-Recherche
benötigen die jeweils passende Netzwerkfreigabe. Die GPU-Anzeige im Backend
ist nicht garantiert verfügbar, da nur der Modellcontainer die GPU erhält.

**Wichtig:** Das bisherige `deploy.sh` unten installiert weiterhin den alten,
nicht authentifizierten Einzelserver und ersetzt damit die integrierte
Variante. Für ice_brain ausschließlich `deploy-brain.sh` verwenden.

## Bisheriger eigenständiger MoE-Chat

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

Das Skript legt `/mnt/data/ice-brain/shared/models/moe` für UID/GID 10001 an. Falls
das Verzeichnis bereits existiert, werden seine Berechtigungen **nicht**
verändert; es muss dem Container gehören und beschreibbar sein. Der Modellcache
bleibt bei Pod-Neustarts und beim Löschen des Deployments erhalten.

## Bauen und deployen

Auf dem Ziel-Node im Repository:

```bash
cd ice_brain/moe_chat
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
kubectl -n ice-brain get pods
kubectl -n ice-brain describe pod -l app=moe-chat
kubectl -n ice-brain logs -f deployment/moe-chat
```

Wenn die GPU noch vom Übersetzer reserviert ist, bleibt der Pod gegebenenfalls
`Pending`. Das Skript stoppt oder verändert keine anderen Deployments.

## Oberfläche und API

Nach erfolgreichem Start: `http://<node-ip>:30862`. Die mitgelieferte
llama.cpp-Oberfläche bietet Chat und Streaming; außerdem ist die
OpenAI-kompatible API unter `/v1/chat/completions` verfügbar, Modellname
`qwen3-30b-a3b`. Modellparameter stehen unter `args` in `k8s/deploy.yaml`;
danach `deploy.sh` erneut ausführen.

Die **authentifizierte ice_brain-Chat-API** kann dieselben persönlichen
Erinnerungen verwenden wie der Chat und extrahiert ausdrücklich genannte
Fakten im Hintergrund. Dazu `/v1/chat/completions` mit einem gültigen
`session_token` aus `/auth/login` aufrufen. Das gilt nicht für direkte Anfragen
an den darunterliegenden llama.cpp-Modellserver: Dieser kennt ice_brains
Erinnerungsspeicher nicht.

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
`kubectl -n ice-brain rollout restart deployment/moe-chat` nötig.

Diese Einstellungen beziehen sich auf die separate llama.cpp-Oberfläche, nicht
auf den ice_brain-Chat. Die Vorgabe wird beim ersten Besuch eines Browsers in dessen Einstellungen
übernommen und ist dort bearbeitbar. Bereits gespeicherte Einstellungen werden
nicht überschrieben: In diesem Fall den Text unter **Settings → System message**
nach einem Deployment der Sprachänderung einmal aktualisieren oder die
Einstellungen auf den Serverstandard zurücksetzen (dabei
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
kubectl -n ice-brain scale deployment/moe-chat --replicas=0
kubectl -n ice-brain scale deployment/moe-chat --replicas=1
```

Beim erneuten Ausführen des Deploy-Skripts wird `replicas: 1` wieder angewandt.
Das Modell bleibt auf dem Host erhalten.

## Tests

```bash
python3 -m unittest discover -s ice_brain/moe_chat/tests
```

Die Tests simulieren Docker und Kubernetes; sie ersetzen keinen Build- und
Inference-Test auf dem Ziel-Node.

Der Browser-Test `tests/thinking-toggle.svelte.test.ts` läuft im llama.cpp-
Quellbaum der im Dockerfile festgelegten Revision: Dort die UI-Anpassung wie
im Dockerfile übernehmen, den Test nach `ui/apps/chat/tests/client/` kopieren
und nach Installation der UI-Abhängigkeiten und von Chromium im Verzeichnis
`ui/apps/chat` mit `npm run test:client -- --run tests/client/thinking-toggle.svelte.test.ts`
ausführen.
