#!/bin/sh
# Fired by cron. Triggers the worker's daily run over HTTP -- the scheduler
# itself holds no pipeline logic or credentials, only a trigger and a URL.
set -eu
. /app/env.sh

url="${WORKER_URL:-http://worker:8001}/runs"
echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) POST ${url}"

http_code=$(curl -sS -o /tmp/run-response.json -w '%{http_code}' -X POST "$url" --max-time 300) || {
  echo "scheduler: request failed (network error)"
  exit 1
}

echo "scheduler: worker responded ${http_code}"
cat /tmp/run-response.json
echo

if [ "$http_code" -ge 400 ]; then
  exit 1
fi
