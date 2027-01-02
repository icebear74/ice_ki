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
template="$script_dir/k8s/brain.yaml"
model_dir=/mnt/data/ice-brain/shared/models/moe
brain_dir=/mnt/data/ice-brain/chat
namespace=${ICE_NAMESPACE:-ice-brain}
stage_only=${STAGE_ONLY:-0}
database=ice_brain_chat_v1
db_user=ice_brain_chat_v1

for registry in "$pull_registry" "$push_registry"; do
  if [[ ! "$registry" =~ ^[a-zA-Z0-9][a-zA-Z0-9.-]*(:[0-9]+)?$ ]]; then
    echo "Invalid registry: $registry" >&2
    exit 2
  fi
done
if [[ ! "$namespace" =~ ^[a-z][a-z0-9-]{0,30}$ || ! "$stage_only" =~ ^[01]$ ||
      ! "$tag" =~ ^[a-zA-Z0-9_][a-zA-Z0-9._-]{0,127}$ ||
      ! "$node" =~ ^[a-zA-Z0-9][a-zA-Z0-9.-]*$ ]]; then
  echo "Invalid IMAGE_TAG or node hostname label." >&2
  exit 2
fi
if (( EUID != 0 )); then
  echo "Run this script as root on the target node." >&2
  exit 1
fi
for cmd in docker kubectl curl findmnt hostname stat sha256sum openssl base64 python3; do
  command -v "$cmd" >/dev/null || { echo "Missing command: $cmd" >&2; exit 1; }
done
if command -v mariadb >/dev/null; then
  mysql=mariadb
elif command -v mysql >/dev/null; then
  mysql=mysql
else
  echo "Install the MariaDB or MySQL client on the target node." >&2
  exit 1
fi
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
gpu_shares=$(kubectl get nodes -l "kubernetes.io/hostname=$node" \
  -o jsonpath='{.items[0].status.allocatable.nvidia\.com/gpu}')
if [[ ! "$gpu_shares" =~ ^[0-9]+$ ]] || (( gpu_shares < 2 )); then
  echo "The node must advertise at least two nvidia.com/gpu shares; enable NVIDIA time-slicing." >&2
  exit 1
fi
db_host=${ICE_DB_HOST:-$(kubectl get nodes -l "kubernetes.io/hostname=$node" -o jsonpath='{.items[0].status.addresses[?(@.type=="InternalIP")].address}')}
if [[ ! "$db_host" =~ ^[a-zA-Z0-9][a-zA-Z0-9.-]*$ ]]; then
  echo "Invalid or missing MariaDB host: $db_host" >&2
  exit 1
fi
version=$("$mysql" -Nse 'SELECT VERSION()')
if [[ ! "$version" =~ ^([0-9]+)\.([0-9]+).*MariaDB ]] ||
   (( BASH_REMATCH[1] < 11 || (BASH_REMATCH[1] == 11 && BASH_REMATCH[2] < 7) )); then
  echo "MariaDB 11.7 or newer is required; found: $version" >&2
  exit 1
fi
docker info >/dev/null
curl --fail --silent --show-error --max-time 5 "http://${push_registry}/v2/" >/dev/null

for dir in "$model_dir" "$brain_dir"; do
  if [[ -L "$dir" || "$(readlink -m "$dir")" != "$dir" ]]; then
    echo "$dir must not be a symbolic link." >&2
    exit 1
  fi
  if [[ ! -d "$dir" ]]; then
    install -d -o 10001 -g 10001 -m 0770 "$dir"
  fi
  if [[ "$(stat -c '%u:%g' "$dir")" != "10001:10001" ]]; then
    echo "$dir must be owned by UID:GID 10001:10001; existing permissions were not changed." >&2
    exit 1
  fi
done

umask 077
tmp=$(mktemp -d)
trap 'rm -f -- "$tmp/db-password" "$tmp/admin-password" "$tmp/client.cnf" "$tmp/manifest.yaml"; rmdir -- "$tmp"' EXIT

kubectl create namespace "$namespace" --dry-run=client -o yaml | kubectl apply -f -
if [[ "$stage_only" == 1 ]]; then
  kubectl -n "$namespace" get deployments -o json |
    python3 "$script_dir/../deploy/check_staging.py" moe-chat
fi
existing_secret=$(kubectl -n "$namespace" get secret ice-brain-credentials --ignore-not-found -o name)
occupied=$("$mysql" -Nse "SELECT (SELECT COUNT(*) FROM information_schema.SCHEMATA WHERE SCHEMA_NAME='$database') + (SELECT COUNT(*) FROM mysql.user WHERE User='$db_user')")
if [[ -z "$existing_secret" ]]; then
  if [[ "$occupied" != 0 ]]; then
    echo "Database or user already exists without the Kubernetes Secret; refusing to change it." >&2
    exit 1
  fi
  openssl rand -hex 32 | tr -d '\n' > "$tmp/db-password"
  openssl rand -hex 24 | tr -d '\n' > "$tmp/admin-password"
  kubectl -n "$namespace" create secret generic ice-brain-credentials \
    --from-file="db-password=$tmp/db-password" \
    --from-file="admin-password=$tmp/admin-password"
else
  kubectl -n "$namespace" get secret ice-brain-credentials -o jsonpath='{.data.db-password}' | base64 --decode > "$tmp/db-password"
  kubectl -n "$namespace" get secret ice-brain-credentials -o jsonpath='{.data.admin-password}' | base64 --decode > "$tmp/admin-password"
fi
db_password=$(<"$tmp/db-password")
admin_password=$(<"$tmp/admin-password")
if [[ ! "$db_password" =~ ^[a-f0-9]{64}$ || ! "$admin_password" =~ ^[a-f0-9]{48}$ ]]; then
  echo "The existing ice-brain-credentials Secret has invalid credentials; it was not changed." >&2
  exit 1
fi

printf '[client]\nuser=%s\npassword=%s\nhost=%s\nprotocol=tcp\ndatabase=%s\n' \
  "$db_user" "$db_password" "$db_host" "$database" > "$tmp/client.cnf"
owner_token=$(printf 'ice-brain-chat-v1:%s' "$db_password" | sha256sum)
owner_token=${owner_token%% *}
if [[ "$occupied" != 0 ]]; then
  recorded=$("$mysql" --defaults-extra-file="$tmp/client.cnf" -Nse \
    'SELECT owner_token FROM ice_brain_setup_owner WHERE id=1' 2>/dev/null) || {
    echo "Existing chat database or account has no valid ownership marker; refusing to change it." >&2
    exit 1
  }
  if [[ "$recorded" != "$owner_token" ]]; then
    echo "Existing chat database or account is not owned by these credentials; refusing to change it." >&2
    exit 1
  fi
fi

if [[ "$occupied" == 0 ]]; then
  printf "CREATE DATABASE \`%s\` CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci;\nCREATE USER '%s'@'%%' IDENTIFIED BY '%s';\nGRANT ALL PRIVILEGES ON \`%s\`.* TO '%s'@'%%';\n" \
    "$database" "$db_user" "$db_password" "$database" "$db_user" | "$mysql"
fi
"$mysql" --defaults-extra-file="$tmp/client.cnf" -Nse 'SELECT 1' >/dev/null || {
  echo "MariaDB is not reachable with the new account at $db_host:3306. Check bind-address and firewall." >&2
  exit 1
}
if [[ "$occupied" == 0 ]]; then
  printf "CREATE TABLE ice_brain_setup_owner (id INT PRIMARY KEY, owner_token CHAR(64) NOT NULL);\nINSERT INTO ice_brain_setup_owner VALUES (1,'%s');\n" "$owner_token" |
    "$mysql" --defaults-extra-file="$tmp/client.cnf"
fi
unset db_password admin_password

model_push="${push_registry}/moe-chat:${tag}"
brain_push="${push_registry}/ice-brain:${tag}"
docker build -t "$model_push" "$script_dir"
docker build -t "$brain_push" "$script_dir/.."
docker push "$model_push"
docker push "$brain_push"
model_id=$(docker image inspect --format '{{.Id}}' "$model_push")
brain_id=$(docker image inspect --format '{{.Id}}' "$brain_push")
if [[ ! "$model_id" =~ ^sha256:[a-f0-9]{64}$ || ! "$brain_id" =~ ^sha256:[a-f0-9]{64}$ ]]; then
  echo "Docker returned an invalid image ID." >&2
  exit 1
fi
checksum=$(sha256sum "$template")
checksum=${checksum%% *}
sed -e "s|registry.example.invalid:5000/moe-chat:1.0|${pull_registry}/moe-chat:${tag}|g" \
    -e "s|registry.example.invalid:5000/ice-brain:1.0|${pull_registry}/ice-brain:${tag}|g" \
    -e "s|NODE_PLACEHOLDER|${node}|g" \
    -e "s|DB_HOST_PLACEHOLDER|${db_host}|g" \
    -e "s|MODEL_IMAGE_ID_PLACEHOLDER|${model_id}|g" \
    -e "s|BACKEND_IMAGE_ID_PLACEHOLDER|${brain_id}|g" \
    -e "s|CONFIG_CHECKSUM_PLACEHOLDER|${checksum}|g" \
    -e "s|namespace: ice-brain|namespace: ${namespace}|g" \
    -e "s|value: ice_brain_moe_v1|value: ${database}|g" "$template" > "$tmp/manifest.yaml"
if [[ "$stage_only" == 1 ]]; then
  sed -i -e 's/^  replicas: 1$/  replicas: 0/' \
    -e 's/^  type: NodePort$/  type: ClusterIP/' \
    -e '/^  externalTrafficPolicy: /d' -e '/^      nodePort: /d' "$tmp/manifest.yaml"
fi
kubectl apply -f "$tmp/manifest.yaml"
if [[ "$stage_only" == 1 ]]; then
  echo "Chat staged in $namespace with zero replicas and an internal service."
  exit 0
fi
echo "Deployment applied; the initial model downloads may take a long time."
echo "Logs: kubectl -n $namespace logs -f deployment/moe-chat -c brain"
kubectl -n "$namespace" rollout status deployment/moe-chat --timeout=125m
echo "Ready: http://${db_host}:30862 (use the node address if ICE_DB_HOST points elsewhere)"
echo "Admin: admin"
echo "Show initial password: kubectl -n $namespace get secret ice-brain-credentials -o jsonpath='{.data.admin-password}' | base64 --decode; echo"
