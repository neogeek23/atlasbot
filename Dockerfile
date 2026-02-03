FROM registry.bstein.dev/bstein/python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app
COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

COPY atlasbot /app/atlasbot

EXPOSE 8090
CMD ["python", "-m", "atlasbot.main"]
