FROM registry.bstein.dev/bstein/atlasbot-base:0.1.0 AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

COPY atlasbot /app/atlasbot

FROM base AS test
COPY tests /app/tests
COPY scripts /app/scripts

FROM base AS runtime
EXPOSE 8090
CMD ["python", "-m", "atlasbot.main"]
