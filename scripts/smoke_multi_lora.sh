#!/usr/bin/env bash
set -euo pipefail

BASE_URL="${BASE_URL:-http://localhost:8000}"
TEXT="${TEXT:-mango ice cream}"
THRESHOLD="${THRESHOLD:-0.5}"

echo "== Waiting for /health =="
for _ in $(seq 1 60); do
  code=$(curl -s -o /tmp/gliner_multi_lora_health.json -w "%{http_code}" "${BASE_URL}/health" || true)
  if [[ "${code}" == "200" ]]; then
    jq . /tmp/gliner_multi_lora_health.json
    break
  fi
  sleep 2
done
if [[ "${code:-}" != "200" ]]; then
  echo "Service did not become healthy at ${BASE_URL}/health" >&2
  exit 1
fi

echo "== Single adapter smoke =="
curl -s -X POST "${BASE_URL}/ner" \
  -H "Content-Type: application/json" \
  -d "{
    \"text\": \"${TEXT}\",
    \"adapter_id\": \"adapter_01\",
    \"threshold\": ${THRESHOLD}
  }" | jq .

echo
echo "== Multi-adapter fanout smoke (adapter_00..adapter_14) =="
tmp_file="$(mktemp)"
trap 'rm -f "${tmp_file}"' EXIT
for i in {00..14}; do
  curl -s -X POST "${BASE_URL}/ner" \
    -H "Content-Type: application/json" \
    -d "{\"text\": \"${TEXT}\", \"adapter_id\": \"adapter_${i}\", \"threshold\": ${THRESHOLD}}" >> "${tmp_file}" &
done
wait
jq -s . "${tmp_file}"
