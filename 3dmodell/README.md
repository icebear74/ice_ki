# Hunyuan3D

Das Buildskript `build-and-push.sh` erzeugt weiterhin das Deployment fuer
Hunyuan3D-2.1 ohne Texturierung. Auf dem Ziel-Node ausfuehren; optional
`KUBERNETES_NODE` auf dessen Kubernetes-Hostname-Label setzen.
Die Ressourcen liegen ebenfalls im gemeinsamen Namespace `ice-brain`.

Modellcache und Ausgaben liegen unter `/mnt/data/ice-brain/3d`, im Container
als `/data` eingebunden. Der Pod wird auf diesen Node festgelegt.
Das Skript verlangt einen eigenen Mount unter `/mnt/data` und ein
Verzeichnis mit UID/GID 10001. Bestehende Berechtigungen werden nicht geaendert.
Die bisherige PVC wird nicht mehr verwendet, aber auch nicht geloescht.
Alte Modelle und Ausgaben werden nicht automatisch kopiert.

Der 3D-Dienst ist noch nicht Bestandteil des gemeinsamen Menue-Setups;
sein Menuepunkt bleibt gesperrt. Die Datenpfade sind bereits vereinheitlicht.
