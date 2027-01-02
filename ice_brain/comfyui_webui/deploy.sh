#!/usr/bin/env bash
set -euo pipefail

if (( $# > 2 )); then
  echo "Aufruf: $0 [REGISTRY_HOST:PORT] [KUBERNETES_NODE]" >&2
  exit 2
fi

pull_registry=${1:-192.168.188.8:5000}
node=${2:-$(hostname -s)}
push_registry=${PUSH_REGISTRY:-127.0.0.1:5000}
tag=${IMAGE_TAG:-1.0}
ready_timeout=${READY_TIMEOUT:-240m}
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
template="$script_dir/deploy/kubernetes.yaml"
namespace=${ICE_NAMESPACE:-ice-brain}
stage_only=${STAGE_ONLY:-0}
model_dir=/mnt/data/ice-brain/shared/models
input_dir=/mnt/data/ice-brain/images/input
data_dir=/mnt/data/ice-brain/images/data

for registry in "$pull_registry" "$push_registry"; do
  if [[ ! "$registry" =~ ^[a-zA-Z0-9][a-zA-Z0-9.-]*(:[0-9]+)?$ ]]; then
    echo "Ungueltige Registry-Adresse: $registry" >&2
    exit 2
  fi
done
if [[ ! "$namespace" =~ ^[a-z][a-z0-9-]{0,30}$ || ! "$stage_only" =~ ^[01]$ ||
      ! "$node" =~ ^[a-zA-Z0-9][a-zA-Z0-9.-]*$ ||
      ! "$tag" =~ ^[a-zA-Z0-9_][a-zA-Z0-9._-]{0,127}$ ||
      ! "$ready_timeout" =~ ^[0-9]+[smh]$ ||
      ! "${SMOKE_TEST:-1}" =~ ^[01]$ ]]; then
  echo "Ungueltiger Node, IMAGE_TAG, READY_TIMEOUT oder SMOKE_TEST." >&2
  exit 2
fi
for cmd in docker kubectl curl findmnt hostname stat sha256sum python3 nvidia-smi; do
  command -v "$cmd" >/dev/null || { echo "Programm fehlt: $cmd" >&2; exit 1; }
done
if [[ "$(hostname -s)" != "$node" && "$(hostname)" != "$node" ]]; then
  echo "Das Skript muss auf dem Ziel-Node $node ausgefuehrt werden." >&2
  exit 1
fi
if [[ "$(findmnt -n -o TARGET --target /mnt/data)" != /mnt/data ]]; then
  echo "/mnt/data ist kein eigener Mount; es wird nichts auf dem Root-Dateisystem angelegt." >&2
  exit 1
fi
if [[ -n "${HF_TOKEN_FILE:-}" && ! -r "$HF_TOKEN_FILE" ]]; then
  echo "HF_TOKEN_FILE ist nicht lesbar." >&2
  exit 1
fi
docker info >/dev/null
docker_root=$(docker info --format '{{.DockerRootDir}}')
if [[ ! -d "$docker_root" ]]; then
  echo "Docker-Root ist nicht lokal verfuegbar: $docker_root" >&2
  exit 1
fi
docker_free_kib=$(df -Pk "$docker_root" | awk 'NR == 2 {print $4}')
if (( docker_free_kib < 10485760 )); then
  echo "Fuer den GPU-Image-Build werden mindestens 10 GiB im Docker-Root benoetigt: $docker_root" >&2
  exit 1
fi
curl --fail --silent --show-error --max-time 5 "http://${push_registry}/v2/" >/dev/null
kubectl get node "$node" >/dev/null
node_label=$(kubectl get node "$node" -o 'jsonpath={.metadata.labels.kubernetes\.io/hostname}')
if [[ "$node_label" != "$node" ]]; then
  echo "Der Kubernetes-Hostname-Label des Nodes stimmt nicht mit $node ueberein: $node_label" >&2
  exit 1
fi
kubectl get runtimeclass nvidia >/dev/null
gpu_count=$(kubectl get node "$node" -o 'jsonpath={.status.allocatable.nvidia\.com/gpu}')
if [[ ! "$gpu_count" =~ ^[0-9]+$ ]] || (( gpu_count < 1 )); then
  echo "Der Kubernetes-Node bietet keine NVIDIA-GPU ueber den Device Plugin an." >&2
  exit 1
fi
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader

# Fail rather than overwriting a NodePort already used by another service.
if [[ "$stage_only" != 1 ]]; then
kubectl get services --all-namespaces -o json | python3 -c '
import json, sys
services = json.load(sys.stdin)["items"]
for service in services:
    meta = service["metadata"]
    for port in service.get("spec", {}).get("ports", []):
        if port.get("nodePort") == 30863 and (meta["namespace"], meta["name"]) != (sys.argv[1], "webui"):
            sys.exit("NodePort 30863 ist bereits belegt: %s/%s" % (meta["namespace"], meta["name"]))
' "$namespace"
fi

for dir in "$model_dir" "$model_dir/checkpoints" "$model_dir/ollama" "$input_dir" "$data_dir"; do
  if [[ -L "$dir" || "$(readlink -m "$dir")" != "$dir" ]]; then
    echo "$dir darf kein symbolischer Link sein." >&2
    exit 1
  fi
  if [[ ! -d "$dir" ]]; then
    if (( EUID == 0 )); then
      install -d -o 10001 -g 10001 -m 0770 "$dir"
    else
      sudo install -d -o 10001 -g 10001 -m 0770 "$dir"
    fi
  fi
  if [[ "$(stat -c '%u:%g' "$dir")" != "10001:10001" ]]; then
    echo "$dir muss UID:GID 10001:10001 gehoeren; bestehende Rechte wurden nicht geaendert." >&2
    exit 1
  fi
  permissions=$(stat -c '%a' "$dir")
  if (( (8#$permissions & 0700) != 0700 )); then
    echo "$dir muss fuer UID 10001 lesbar, beschreibbar und betretbar sein." >&2
    exit 1
  fi
done
if [[ ! -f "$model_dir/checkpoints/juggernautXL_ragnarok.safetensors" ||
      ! -f "$model_dir/checkpoints/RealVisXL_V5.0_fp16.safetensors" ]]; then
  available_kib=$(df -Pk "$model_dir" | awk 'NR == 2 {print $4}')
  if (( available_kib < 17825792 )); then
    echo "Fuer Modell-Downloads werden mindestens 17 GiB freier Platz unter /mnt/data benoetigt." >&2
    exit 1
  fi
fi

if ! kubectl get namespace "$namespace" >/dev/null 2>&1; then
  kubectl create namespace "$namespace"
fi
if [[ "$stage_only" == 1 ]]; then
  kubectl -n "$namespace" get deployments -o json |
    python3 "$script_dir/../deploy/check_staging.py" comfyui ollama webui
fi
if [[ -n "${HF_TOKEN_FILE:-}" ]]; then
  kubectl -n "$namespace" create configmap comfyui-huggingface \
    --from-file="HF_TOKEN=$HF_TOKEN_FILE" --dry-run=client -o yaml | kubectl apply --server-side -f -
fi
config_version=$(kubectl -n "$namespace" get configmap comfyui-huggingface \
  --ignore-not-found -o 'jsonpath={.metadata.resourceVersion}')
secret_version=$(kubectl -n "$namespace" get secret comfyui-huggingface \
  --ignore-not-found -o 'jsonpath={.metadata.resourceVersion}')
app_push="${push_registry}/comfyui-webui:${tag}"
app_pull="${pull_registry}/comfyui-webui:${tag}"
comfy_push="${push_registry}/comfyui-p100:${tag}"
comfy_pull="${pull_registry}/comfyui-p100:${tag}"
docker build -t "$app_push" "$script_dir"
docker build -f "$script_dir/deploy/Dockerfile.comfyui" -t "$comfy_push" "$script_dir"
docker push "$app_push"
docker push "$comfy_push"
app_id=$(docker image inspect --format '{{.Id}}' "$app_push")
comfy_id=$(docker image inspect --format '{{.Id}}' "$comfy_push")
if [[ ! "$app_id" =~ ^sha256:[a-f0-9]{64}$ || ! "$comfy_id" =~ ^sha256:[a-f0-9]{64}$ ]]; then
  echo "Docker hat eine ungueltige Image-ID geliefert." >&2
  exit 1
fi
config_hash=$(sha256sum "$template" "$script_dir/deploy/models.json" | sha256sum)
config_hash=${config_hash%% *}
hf_hash=$(printf '%s:%s' "$config_version" "$secret_version" | sha256sum)
hf_hash=${hf_hash%% *}
manifest=$(mktemp)
trap 'rm -f -- "$manifest"' EXIT
sed -e "s|APP_IMAGE_ID|$app_id|g" \
    -e "s|COMFY_IMAGE_ID|$comfy_id|g" \
    -e "s|HF_CONFIG_HASH|$hf_hash|g" \
    -e "s|CONFIG_HASH|$config_hash|g" \
    -e "s|APP_IMAGE|$app_pull|g" \
    -e "s|COMFY_IMAGE|$comfy_pull|g" \
    -e "s|NODE_NAME|$node|g" \
    -e "s|namespace: ice-brain|namespace: $namespace|g" "$template" > "$manifest"
if [[ "$stage_only" == 1 ]]; then
  sed -i -e 's/^  replicas: 1$/  replicas: 0/' \
    -e 's/^  type: NodePort$/  type: ClusterIP/' \
    -e '/^      nodePort: /d' "$manifest"
fi
kubectl apply -f "$manifest"
if [[ "$stage_only" == 1 ]]; then
  echo "Images staged in $namespace with zero replicas and internal services."
  exit 0
fi

echo "Warte auf Downloads und Deployments. Das kann mehrere Stunden dauern."
for deployment in ollama webui comfyui; do
  if ! kubectl -n "$namespace" rollout status "deployment/$deployment" --timeout="$ready_timeout"; then
    kubectl -n "$namespace" get pods -o wide
    echo "Fehlerdetails: kubectl -n $namespace describe pods" >&2
    echo "Downloads: kubectl -n $namespace logs deployment/comfyui -c download-checkpoints" >&2
    echo "Bei HTTP/HTTPS-Image-Pull-Fehlern die Registry-Konfiguration des Kubernetes-Nodes pruefen." >&2
    exit 1
  fi
done
if [[ "${SMOKE_TEST:-1}" == 1 ]]; then
  kubectl -n "$namespace" exec deployment/webui -c webui -- python /app/deploy/smoke_test.py
else
  echo "GPU-Bildtest explizit uebersprungen (SMOKE_TEST=0)."
fi
echo "WebUI: http://${node}:30863"
echo "Erstpasswort auf dem Node: $data_dir/bootstrap_credentials.txt (nach Anmeldung loeschen)."
