#!/usr/bin/env bash
set -e

echo "🛑 Cleaning up old containers..."
docker stop app-smoke-test 2>/dev/null || true
docker rm -f app-smoke-test 2>/dev/null || true

echo "📦 Building local Docker image..."
docker build -t gliner:local .

echo "🚀 Starting container..."
# Note: This assumes you have models downloaded locally at ./model-cache
docker run -d \
  --name "app-smoke-test" \
  --publish "8080:8080" \
  --cpus="2.0" \
  --memory="6g" \
  -v "$PWD/models/gliner_ner:/models/gliner_ner:ro" \
  -e GLINER_NER_BASE_PATH=/models/gliner_ner \
  -e GLINER_DEPLOYMENT_ID=v0 \
  gliner:local

echo "⏳ Waiting for container to respond..."
for i in $(seq 1 45); do
  code=$(curl -s -o /dev/null -w "%{http_code}" "http://127.0.0.1:8080/tag?q=ping" || true)
  if [ "$code" = "200" ] || [ "$code" = "503" ]; then
    break
  fi
  sleep 2
done

echo "🔥 Running Smoke Tests..."
EXPECT_MODEL=true bash scripts/ci_smoke_http.sh

#echo "✅ Success! Tearing down..."
#docker stop app-smoke-test && docker rm app-smoke-test