#!/bin/sh
# Renders the crontab from $CRON_SCHEDULE (default: daily 06:00 container time)
# and persists the container env so the cron job -- which busybox crond runs
# in a near-empty environment -- can still see WORKER_URL etc.
set -eu

CRON_SCHEDULE="${CRON_SCHEDULE:-0 6 * * *}"

printenv | sed -E "s/^([A-Za-z_][A-Za-z0-9_]*)=(.*)$/export \1='\2'/" > /app/env.sh
chmod 600 /app/env.sh

echo "${CRON_SCHEDULE} /app/run-daily.sh >> /proc/1/fd/1 2>&1" > /etc/crontabs/root

echo "scheduler starting: cron='${CRON_SCHEDULE}' worker_url='${WORKER_URL:-unset}'"
exec crond -f -l 8
