#!/usr/bin/env bash
set -euo pipefail

if (( $# != 2 )); then
  echo "Usage: $0 K3S_REGISTRY_HOST:PORT NODE_HOSTNAME_LABEL" >&2
  exit 2
fi

pull_registry=$1
node=$2
push_registry=${PUSH_REGISTRY:-127.0.0.1:5000}
tag=${IMAGE_TAG:-1.0}
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
template="$script_dir/k8s/deploy.yaml"
data_dir=/mnt/data/ice-brain/shared/models/moe
placeholder=registry.example.invalid:5000/moe-chat:1.0
namespace=${ICE_NAMESPACE:-ice-brain}

for registry in "$pull_registry" "$push_registry"; do
  if [[ ! "$registry" =~ ^[a-zA-Z0-9][a-zA-Z0-9.-]*(:[0-9]+)?$ ]]; then
    echo "Invalid registry: $registry" >&2
    exit 2
  fi
done
if [[ ! "$namespace" =~ ^[a-z][a-z0-9-]{0,30}$ ||
      ! "$tag" =~ ^[a-zA-Z0-9_][a-zA-Z0-9._-]{0,127}$ ||
      ! "$node" =~ ^[a-zA-Z0-9][a-zA-Z0-9.-]*$ ]]; then
  echo "Invalid IMAGE_TAG or node hostname label." >&2
  exit 2
fi

for cmd in docker kubectl curl findmnt hostname stat sha256sum; do
  command -v "$cmd" >/dev/null || { echo "Missing command: $cmd" >&2; exit 1; }
done
if [[ "$(hostname -s)" != "$node" ]]; then
  echo "Run this script on the target node; its short hostname must match $node." >&2
  exit 1
fi
if [[ "$(findmnt -n -o TARGET --target /mnt/data)" != /mnt/data ]]; then
  echo "/mnt/data is not a mounted filesystem; refusing to write to the root filesystem." >&2
  exit 1
fi
kubectl get nodes -l "kubernetes.io/hostname=$node" -o name | grep -q '^node/' || {
  echo "No Kubernetes node has hostname label $node." >&2
  exit 1
}
docker info >/dev/null
curl --fail --silent --show-error --max-time 5 "http://${push_registry}/v2/" >/dev/null

if [[ -L "$data_dir" || "$(readlink -m "$data_dir")" != "$data_dir" ]]; then
  echo "$data_dir must not be a symbolic link." >&2
  exit 1
fi
if [[ ! -d "$data_dir" ]]; then
  if (( EUID == 0 )); then
    install -d -o 10001 -g 10001 -m 0770 "$data_dir"
  else
    sudo install -d -o 10001 -g 10001 -m 0770 "$data_dir"
  fi
fi
if [[ "$(stat -c '%u:%g' "$data_dir")" != "10001:10001" ]]; then
  echo "$data_dir must be owned by UID:GID 10001:10001; existing permissions were not changed." >&2
  exit 1
fi
if ! grep -Fq "$placeholder" "$template" || ! grep -Fq NODE_PLACEHOLDER "$template" ||
   ! grep -Fq IMAGE_ID_PLACEHOLDER "$template" ||
   ! grep -Fq CONFIG_CHECKSUM_PLACEHOLDER "$template"; then
  echo "Deployment template is missing a placeholder." >&2
  exit 1
fi

push_image="${push_registry}/moe-chat:${tag}"
pull_image="${pull_registry}/moe-chat:${tag}"
docker build -t "$push_image" "$script_dir"
docker push "$push_image"
image_id=$(docker image inspect --format '{{.Id}}' "$push_image")
if [[ ! "$image_id" =~ ^sha256:[a-f0-9]{64}$ ]]; then
  echo "Docker returned an invalid image ID." >&2
  exit 1
fi
manifest=$(mktemp)
trap 'rm -f -- "$manifest"' EXIT
config_checksum=$(sha256sum "$template")
config_checksum=${config_checksum%% *}
sed -e "s|${placeholder}|${pull_image}|g" \
    -e "s|NODE_PLACEHOLDER|${node}|g" \
    -e "s|namespace: ice-brain|namespace: ${namespace}|g" \
    -e "0,/^  name: ice-brain$/s//  name: ${namespace}/" \
    -e "s|IMAGE_ID_PLACEHOLDER|${image_id}|g" \
    -e "s|CONFIG_CHECKSUM_PLACEHOLDER|${config_checksum}|g" "$template" > "$manifest"
kubectl apply -f "$manifest"
echo "Deployment applied. The model download can take a long time."
echo "Logs: kubectl -n $namespace logs -f deployment/moe-chat"
kubectl -n "$namespace" rollout status deployment/moe-chat --timeout=125m
echo "Ready: http://${node}:30862"
