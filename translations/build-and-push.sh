#!/usr/bin/env bash
set -euo pipefail

if (( $# > 2 )); then
  echo "Usage: $0 [K3S_REGISTRY_HOST:PORT] [OUTPUT_MANIFEST]" >&2
  exit 2
fi

push_registry=${PUSH_REGISTRY:-127.0.0.1:5000}
pull_registry=${1:-$push_registry}
tag=${IMAGE_TAG:-1.0}
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
template="${script_dir}/k8s/deploy.yaml"
prompts_config="${script_dir}/k8s/prompts-configmap.yaml"
output=${2:-/tmp/translations-deploy.yaml}
fp16_output="${output%.yaml}-fp16.yaml"
q8_output="${output%.yaml}-q8.yaml"
data_dir=/mnt/data/ice-brain/translation

case "$pull_registry" in
  ""|*[!a-zA-Z0-9.:-]*) echo "Registry must be a hostname or IP with optional port." >&2; exit 2 ;;
esac
case "$tag" in
  ""|*[!a-zA-Z0-9._-]*) echo "Invalid IMAGE_TAG." >&2; exit 2 ;;
esac
if [[ "$output" == "$fp16_output" || "$output" == "$template" || "$output" == "$prompts_config" ||
      "$fp16_output" == "$template" || "$fp16_output" == "$prompts_config" ||
      "$q8_output" == "$template" || "$q8_output" == "$prompts_config" ]]; then
  echo "Choose an output path other than the source manifests." >&2
  exit 2
fi
if [[ "$(findmnt -n -o TARGET --target /mnt/data)" != /mnt/data ]]; then
  echo "/mnt/data must be mounted on the build node." >&2
  exit 1
fi

if [[ -L "$data_dir" || "$(readlink -m "$data_dir")" != "$data_dir" ]]; then
  echo "$data_dir must not be a symbolic link." >&2
  exit 1
fi
if [[ ! -d "$data_dir" ]]; then
if (( EUID == 0 )); then
  install -d -o 10001 -g 10001 -m 0770 "$data_dir"
elif command -v sudo > /dev/null 2>&1; then
  sudo install -d -o 10001 -g 10001 -m 0770 "$data_dir"
else
  echo "sudo is required to create $data_dir for Kubernetes UID/GID 10001." >&2
  exit 1
fi
fi
if [[ "$(stat -c '%u:%g' "$data_dir")" != "10001:10001" ]]; then
  echo "$data_dir must be owned by UID:GID 10001:10001; existing permissions were not changed." >&2
  exit 1
fi

if ! curl --fail --silent --show-error --max-time 5 "http://${push_registry}/v2/" > /dev/null; then
  echo "Push registry not reachable at http://${push_registry}/v2/." >&2
  exit 1
fi

image="${push_registry}/translations:${tag}"
docker build -t "$image" "$script_dir"
docker push "$image"

placeholder="registry.example.invalid:5000/translations:1.0"
if ! grep -Fq "$placeholder" "$template"; then
  echo "Image placeholder not found in $template" >&2
  exit 1
fi
if ! grep -Fq 'value: "4bit"' "$template"; then
  echo "Precision placeholder not found in $template" >&2
  exit 1
fi
if ! grep -Fq 'value: tencent/Hy-MT2-7B' "$template"; then
  echo "Model placeholder not found in $template" >&2
  exit 1
fi
{
  sed "s|${placeholder}|${pull_registry}/translations:${tag}|" "$template"
  printf '\n---\n'
  cat "$prompts_config"
} > "$output"
{
  sed -e "s|${placeholder}|${pull_registry}/translations:${tag}|" \
      -e 's|value: "4bit"|value: "fp16"|' "$template"
  printf '\n---\n'
  cat "$prompts_config"
} > "$fp16_output"
echo "Pushed $image"
echo "4-bit: kubectl apply -f $output"
echo "FP16:  kubectl apply -f $fp16_output"

q8_image="${push_registry}/translations:${tag}-q8"
docker build -f "$script_dir/Dockerfile.q8" -t "$q8_image" "$script_dir"
docker push "$q8_image"
{
  sed -e "s|${placeholder}|${pull_registry}/translations:${tag}-q8|" \
      -e 's|value: "4bit"|value: "q8"|' \
      -e 's|value: tencent/Hy-MT2-7B|value: unsloth/Hy-MT2-7B-GGUF|' "$template"
  printf '\n---\n'
  cat "$prompts_config"
} > "$q8_output"
echo "Pushed $q8_image"
echo "Choose ONE deployment (switching replaces the existing deployment):"
echo "4-bit: kubectl apply -f $output"
echo "FP16:  kubectl apply -f $fp16_output"
echo "Q8:    kubectl apply -f $q8_output"
