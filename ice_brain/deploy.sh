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
ready_timeout=${READY_TIMEOUT:-300s}
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
template="$script_dir/deploy/menu.yaml"
namespace=ice-brain
database=ice_brain_menu_v1
db_user=ice_brain_menu_v1
secret=ice-menu-credentials

for registry in "$pull_registry" "$push_registry"; do
  if [[ ! "$registry" =~ ^[a-zA-Z0-9][a-zA-Z0-9.-]*(:[0-9]+)?$ ]]; then
    echo "Invalid registry: $registry" >&2
    exit 2
  fi
done
if [[ ! "$tag" =~ ^[a-zA-Z0-9_][a-zA-Z0-9._-]{0,127}$ ||
      ! "$node" =~ ^[a-zA-Z0-9][a-zA-Z0-9.-]*$ ||
      ! "$ready_timeout" =~ ^[0-9]+[smh]$ ]]; then
  echo "Invalid IMAGE_TAG, node hostname label, or READY_TIMEOUT." >&2
  exit 2
fi
if (( EUID != 0 )); then
  echo "Run this script as root on the target node." >&2
  exit 1
fi
for cmd in docker kubectl curl findmnt hostname stat sha256sum openssl base64 python3 install mktemp tr readlink; do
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
if [[ -L /mnt/data ]]; then
  echo "/mnt/data must not be a symbolic link." >&2
  exit 1
fi
kubectl get nodes -l "kubernetes.io/hostname=$node" -o name | grep -q '^node/' || {
  echo "No Kubernetes node has hostname label $node." >&2
  exit 1
}
db_host=${ICE_DB_HOST:-$(kubectl get nodes -l "kubernetes.io/hostname=$node" \
  -o jsonpath='{.items[0].status.addresses[?(@.type=="InternalIP")].address}')}
if [[ ! "$db_host" =~ ^[a-zA-Z0-9][a-zA-Z0-9.-]*$ ]]; then
  echo "Invalid or missing MariaDB host: $db_host" >&2
  exit 1
fi
version=$("$mysql" -Nse 'SELECT VERSION()' 2>/dev/null) || {
  echo "Could not query the existing MariaDB server with the local client." >&2
  exit 1
}
if [[ ! "$version" =~ ^([0-9]+)\.([0-9]+).*MariaDB ]] ||
   (( BASH_REMATCH[1] < 11 || (BASH_REMATCH[1] == 11 && BASH_REMATCH[2] < 7) )); then
  echo "MariaDB 11.7 or newer is required; found: $version" >&2
  exit 1
fi
docker info >/dev/null
curl --fail --silent --show-error --max-time 5 "http://${push_registry}/v2/" >/dev/null
kubectl get services --all-namespaces -o json | python3 -c '
import json, sys
for service in json.load(sys.stdin)["items"]:
    metadata = service["metadata"]
    for port in service.get("spec", {}).get("ports", []):
        if port.get("nodePort") == 30864 and (metadata["namespace"], metadata["name"]) != ("ice-brain", "menu"):
            sys.exit("NodePort 30864 is already in use: %s/%s" % (metadata["namespace"], metadata["name"]))
'

data_dirs=(
  /mnt/data/ice-brain
  /mnt/data/ice-brain/shared
  /mnt/data/ice-brain/shared/models
  /mnt/data/ice-brain/shared/models/moe
  /mnt/data/ice-brain/shared/models/checkpoints
  /mnt/data/ice-brain/shared/models/ollama
  /mnt/data/ice-brain/chat
  /mnt/data/ice-brain/images
  /mnt/data/ice-brain/images/input
  /mnt/data/ice-brain/images/data
  /mnt/data/ice-brain/menu
  /mnt/data/ice-brain/translation
  /mnt/data/ice-brain/3d
  /mnt/data/ice-brain/music
)
for dir in "${data_dirs[@]}"; do
  if [[ -L "$dir" || "$(readlink -m -- "$dir")" != "$dir" ]]; then
    echo "$dir or one of its parent directories must not be a symbolic link." >&2
    exit 1
  fi
  if [[ ! -d "$dir" ]]; then
    install -d -o 10001 -g 10001 -m 0770 "$dir"
  fi
  resolved_dir=$(readlink -f -- "$dir") || {
    echo "Could not resolve $dir safely." >&2
    exit 1
  }
  if [[ "$resolved_dir" != "$dir" ]]; then
    echo "$dir or one of its parent directories must not be a symbolic link." >&2
    exit 1
  fi
  if [[ "$(stat -c '%u:%g' "$dir")" != "10001:10001" ]]; then
    echo "$dir must be owned by UID:GID 10001:10001; existing permissions were not changed." >&2
    exit 1
  fi
  permissions=$(stat -c '%a' "$dir")
  if (( (8#$permissions & 0700) != 0700 )); then
    echo "$dir must be readable, writable, and searchable for UID 10001." >&2
    exit 1
  fi
done

kubectl create namespace "$namespace" --dry-run=client -o yaml | kubectl apply -f - >/dev/null
existing_secret=$(kubectl -n "$namespace" get secret "$secret" --ignore-not-found -o name)
occupied=$("$mysql" -Nse "SELECT (SELECT COUNT(*) FROM information_schema.SCHEMATA WHERE SCHEMA_NAME='$database') + (SELECT COUNT(*) FROM mysql.user WHERE User='$db_user')" 2>/dev/null) || {
  echo "Could not safely check whether the menu database or account already exists." >&2
  exit 1
}
if [[ "$occupied" != 0 && -z "$existing_secret" ]]; then
  echo "Database or user already exists without the Kubernetes Secret; refusing to change it." >&2
  exit 1
fi

umask 077
tmp=$(mktemp -d "$script_dir/.setup.XXXXXX")
cleanup() {
  rm -f -- "$tmp/db-password" "$tmp/admin-password" "$tmp/client.cnf" \
    "$tmp/admin.out" "$tmp/admin.err" "$tmp/manifest.yaml"
  if ! rmdir -- "$tmp"; then
    echo "Could not remove temporary setup directory $tmp." >&2
  fi
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

if [[ -z "$existing_secret" ]]; then
  openssl rand -hex 32 | tr -d '\n' > "$tmp/db-password"
  openssl rand -hex 24 | tr -d '\n' > "$tmp/admin-password"
  kubectl -n "$namespace" create secret generic "$secret" \
    --from-file="db-password=$tmp/db-password" \
    --from-file="admin-password=$tmp/admin-password" >/dev/null
else
  kubectl -n "$namespace" get secret "$secret" \
    -o 'jsonpath={.data.db-password}' | base64 --decode > "$tmp/db-password"
  kubectl -n "$namespace" get secret "$secret" \
    -o 'jsonpath={.data.admin-password}' | base64 --decode > "$tmp/admin-password"
fi
db_password=$(<"$tmp/db-password")
admin_password=$(<"$tmp/admin-password")
if [[ ! "$db_password" =~ ^[a-f0-9]{64}$ || ! "$admin_password" =~ ^[a-f0-9]{48}$ ]]; then
  echo "The existing $secret Secret has invalid credentials; it was not changed." >&2
  exit 1
fi

printf '[client]\nuser=%s\npassword=%s\nhost=%s\nprotocol=tcp\ndatabase=%s\n' \
  "$db_user" "$db_password" "$db_host" "$database" > "$tmp/client.cnf"
if [[ "$occupied" == 0 ]]; then
  printf "CREATE DATABASE \`%s\` CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci;\nCREATE USER '%s'@'%%' IDENTIFIED BY '%s';\nGRANT ALL PRIVILEGES ON \`%s\`.* TO '%s'@'%%';\n" \
    "$database" "$db_user" "$db_password" "$database" "$db_user" |
    "$mysql" >"$tmp/admin.out" 2>"$tmp/admin.err" || {
      echo "Could not provision the menu database and its restricted account." >&2
      exit 1
    }
fi
"$mysql" --defaults-extra-file="$tmp/client.cnf" -Nse 'SELECT 1' >/dev/null 2>&1 || {
  echo "MariaDB account verification failed at $db_host:3306; check the service, bind-address, and firewall." >&2
  exit 1
}
unset db_password admin_password
settings_table=$("$mysql" -Nse "SELECT COUNT(*) FROM information_schema.TABLES WHERE TABLE_SCHEMA='$database' AND TABLE_NAME='menu_secrets'")
if [[ ! "$settings_table" =~ ^[0-9]+$ ]]; then
  echo "Could not check encrypted settings safely." >&2
  exit 1
fi
encrypted_values=0
if (( settings_table > 0 )); then
  encrypted_values=$("$mysql" -Nse "SELECT COUNT(*) FROM \`$database\`.menu_secrets")
fi
if [[ ! "$encrypted_values" =~ ^[0-9]+$ ]]; then
  echo "Could not count encrypted settings safely." >&2
  exit 1
fi
python3 "$script_dir/menu/keyfile.py" /mnt/data/ice-brain/menu/encryption.key "$encrypted_values"

STAGE_ONLY=1 ICE_NAMESPACE=ice-brain \
  bash "$script_dir/moe_chat/deploy-brain.sh" "$pull_registry" "$node"
STAGE_ONLY=1 ICE_NAMESPACE=ice-brain \
  bash "$script_dir/comfyui_webui/deploy.sh" "$pull_registry" "$node"

menu_push="${push_registry}/ice-brain-menu:${tag}"
menu_pull="${pull_registry}/ice-brain-menu:${tag}"
docker build -f "$script_dir/menu/Dockerfile" -t "$menu_push" "$script_dir"
docker push "$menu_push"
menu_id=$(docker image inspect --format '{{.Id}}' "$menu_push")
if [[ ! "$menu_id" =~ ^sha256:[a-f0-9]{64}$ ]]; then
  echo "Docker returned an invalid menu image ID." >&2
  exit 1
fi
config_hash=$(sha256sum "$template")
config_hash=${config_hash%% *}
sed -e "s|MENU_IMAGE_ID_PLACEHOLDER|$menu_id|g" \
    -e "s|MENU_CONFIG_HASH_PLACEHOLDER|$config_hash|g" \
    -e "s|registry.example.invalid:5000/ice-brain-menu:1.0|${menu_pull}|g" \
    -e "s|NODE_PLACEHOLDER|${node}|g" \
    -e "s|DB_HOST_PLACEHOLDER|${db_host}|g" "$template" > "$tmp/manifest.yaml"
kubectl apply -f "$tmp/manifest.yaml"
kubectl -n "$namespace" rollout status deployment/menu --timeout="$ready_timeout"

echo "Menu: http://${node}:30864"
echo "Admin: admin"
echo "Show initial password: kubectl -n $namespace get secret $secret -o jsonpath='{.data.admin-password}' | base64 --decode; echo"
echo "Chat and image services are staged but disabled; modules remain unavailable until their authenticated adapters and GPU coordinator are implemented."
