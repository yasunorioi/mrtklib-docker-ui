#!/usr/bin/env bash
# Start the MRTKLIB Web UI (Docker) and open it in the browser.
cd "$(dirname "$(readlink -f "$0")")" || exit 1
docker compose up -d || { echo "docker compose up failed"; read -rp "press enter"; exit 1; }
for i in $(seq 1 40); do
  curl -sf http://127.0.0.1:8080/api/health >/dev/null 2>&1 && break
  sleep 1
done
xdg-open http://127.0.0.1:8080 >/dev/null 2>&1 &
