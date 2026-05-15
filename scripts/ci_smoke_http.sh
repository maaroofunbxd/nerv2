#!/usr/bin/env bash
set -euo pipefail

BASE="${BASE_URL:-http://127.0.0.1:8080}"
QUERY="${SMOKE_QUERY:-mango icecream}"

echo "GET ${BASE}/tag?q=${QUERY// /+}"

code=$(curl -s -o /tmp/nerv2_tag.json -w "%{http_code}" "${BASE}/tag?q=${QUERY// /+}")

echo "HTTP ${code}"
cat /tmp/nerv2_tag.json
echo

if [[ "${EXPECT_MODEL:-false}" == "true" ]]; then
  if [[ "${code}" != "200" ]]; then
    echo "Expected HTTP 200 when model is present, got ${code}" >&2
    exit 1
  fi
  python3 << 'PY'
import json, sys
with open("/tmp/nerv2_tag.json") as f:
    d = json.load(f)
data = d.get("data") or {}
tags = data.get("tags")
if not isinstance(tags, list):
    print("missing data.tags array", file=sys.stderr)
    sys.exit(1)
print("OK:", len(tags), "tag(s)")
PY
else
  if [[ "${code}" == "503" ]]; then
    python3 << 'PY'
import json, sys
with open("/tmp/nerv2_tag.json") as f:
    d = json.load(f)
if "error" not in d:
    print("expected error field for 503", file=sys.stderr)
    sys.exit(1)
print("OK: 503 without model (expected in CI without AWS secrets)")
PY
    exit 0
  fi
  if [[ "${code}" == "200" ]]; then
    echo "Unexpected 200 without model bundle — did you mount weights?" >&2
    exit 1
  fi
  echo "Unexpected status ${code}" >&2
  exit 1
fi
