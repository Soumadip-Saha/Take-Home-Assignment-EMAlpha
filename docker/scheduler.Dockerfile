FROM alpine:3.20

RUN apk add --no-cache curl tzdata

WORKDIR /app
COPY docker/scheduler/run-daily.sh /app/run-daily.sh
COPY docker/scheduler/entrypoint.sh /app/entrypoint.sh
RUN chmod +x /app/run-daily.sh /app/entrypoint.sh

ENTRYPOINT ["/app/entrypoint.sh"]
