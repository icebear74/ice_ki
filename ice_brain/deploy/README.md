# Ice Brain gemeinsames Setup

Das wiederholbare Setup stellt das CPU-only-Anmeldemenü bereit und baut Chat und
Bilder zunächst nur als deaktivierte Staging-Deployments. Module bleiben
gesperrt, bis authentifizierte Adapter und die GPU-Koordination implementiert
sind. Es startet keine GPU-Workloads und verändert keine bereits laufenden
Deployments. Übersetzung und 3D werden in dieser Phase nicht gebaut.

## Voraussetzungen

- Als `root` direkt auf dem Zielnode des k3s-Clusters ausführen; dessen kurzer
  Hostname muss dem Kubernetes-Label `kubernetes.io/hostname` entsprechen.
- `/mnt/data` muss ein eigener Mount sein. Die Setup-Verzeichnisse darunter
  (`ice-brain/shared/models`, `moe`, `checkpoints`, `ollama`, `chat`,
  `images/input`, `images/data` und `menu`) werden angelegt, falls erforderlich,
  und müssen UID:GID `10001:10001` gehören. Vorhandene Eigentümer werden nicht
  rekursiv geändert; Symlinks in den Verzeichnispfaden werden abgelehnt.
  `translation`, `3d` und `music` werden für die weiteren Module vorbereitet.
- Docker, kubectl, curl, OpenSSL, Python 3, die üblichen Coreutils sowie der
  MariaDB-Client (`mariadb` oder `mysql`) müssen verfügbar sein. Der bereits
  betriebene MariaDB-Server muss Version 11.7 oder neuer sein und vom Node
  erreichbar sein.
  Lokaler administrativer MariaDB-Zugriff muss mit dem Client ohne weitere
  Parameter funktionieren. Die Pod-Netze müssen MariaDB an Port 3306 erreichen.
- Der Push-Registry-Endpunkt muss lokal unter `PUSH_REGISTRY` erreichbar und
  für k3s als Pull-Registry eingerichtet sein.
- NVIDIA-Runtime und Device Plugin auf dem P100-Node; das Chat-Setup verlangt
  mindestens zwei GPU-Time-Slicing-Shares. Docker benötigt mindestens 10 GiB
  freien Build-Speicher, die spätere Bildmodellablage mindestens 17 GiB.
  Das Skript installiert keine Treiber und verändert keine Cluster-Runtime.

## Ausführen

Im Repository:

```bash
sudo PUSH_REGISTRY=127.0.0.1:5000 \
  bash ice_brain/deploy.sh REGISTRY_HOST:PORT K3S_NODE_HOSTNAME
```

Für den bekannten Node beispielsweise:

```bash
sudo bash ice_brain/deploy.sh 192.168.188.8:5000 ice-nas
```

Das erste Argument ist die Registry-Adresse, von der der Cluster Images zieht;
`PUSH_REGISTRY` ist die Registry, zu der Docker pusht. `IMAGE_TAG` und
`READY_TIMEOUT` können optional gesetzt werden. Wenn die MariaDB nicht unter
der internen Node-IP erreichbar ist, kann `ICE_DB_HOST` ihren erreichbaren
Hostnamen oder ihre IP angeben.

Das Setup legt separat `ice_brain_menu_v1` und den gleichnamigen DB-Benutzer
an. Es erstellt `ice-menu-credentials` im Namespace `ice-brain`; bei erneutem
Setup werden diese vorhandenen Zugangsdaten wiederverwendet. Eine bereits
vorhandene Datenbank oder ein Benutzer ohne dieses Secret führt zum Abbruch,
ohne bestehende Datenbankobjekte zu ändern.

Nach erfolgreichem Setup ist das Menü erreichbar unter
`http://K3S_NODE_HOSTNAME:30864` (nur in einem entsprechend abgesicherten
Netzwerk verwenden). Benutzername des initialen Kontos: `admin`. Das
Passwort wird nicht ausgegeben; zum Abruf auf dem Node:

```bash
kubectl -n ice-brain get secret ice-menu-credentials \
  -o jsonpath='{.data.admin-password}' | base64 --decode; echo
```

Chat und Bilder sind unter `ice-brain-chat` und `ice-brain-images` mit
Replikazahl null und internen ClusterIP-Services vorbereitet. Das Setup stoppt
nicht eigenmächtig bereits aktive Deployments. Falls eine Staging-Aktualisierung
wegen bestehender aktiver Deployments abgelehnt wird, diese zuerst bewusst
prüfen und den Setup-Lauf anschließend wiederholen.
