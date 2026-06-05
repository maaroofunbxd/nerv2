#!/usr/bin/env bash
set -euo pipefail

BASE_URL="${BASE_URL:-http://localhost:8000}"
TEXT="${TEXT:-mango ice cream}"
THRESHOLD="${THRESHOLD:-0.5}"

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
