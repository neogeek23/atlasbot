import asyncio
import json
import logging
from collections.abc import Awaitable, Callable
from typing import Any

from nats.aio.client import Client as NATS
from nats.js.errors import NotFoundError

from atlasbot.config import Settings

log = logging.getLogger(__name__)


class QueueManager:
    """Manage optional NATS-backed work queue processing."""

    def __init__(self, settings: Settings, handler: Callable[[dict[str, Any]], Awaitable[dict[str, Any]]]) -> None:
        self._settings = settings
        self._handler = handler
        self._nc: NATS | None = None
        self._js = None
        self._worker_task: asyncio.Task | None = None

    async def start(self) -> None:
        """Connect to NATS and start the worker loop when queueing is enabled."""

        if not self._settings.queue_enabled:
            return
        self._nc = NATS()
        await self._nc.connect(self._settings.nats_url)
        self._js = self._nc.jetstream()
        await self._ensure_stream()
        self._worker_task = asyncio.create_task(self._worker_loop())

    async def stop(self) -> None:
        """Drain the NATS connection and cancel background work."""

        if self._worker_task:
            self._worker_task.cancel()
        if self._nc:
            await self._nc.drain()

    async def submit(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Submit work to NATS or fall back to direct handling."""

        if not self._settings.queue_enabled:
            return await self._handler(payload)
        if not self._nc or not self._js:
            raise RuntimeError("queue not initialized")
        reply = self._nc.new_inbox()
        sub = await self._nc.subscribe(reply)
        envelope = {"reply": reply, "payload": payload}
        await self._js.publish(self._settings.nats_subject, json.dumps(envelope).encode())
        mode = (payload.get("mode") or "").strip().lower()
        if mode == "genius":
            timeout = self._settings.nats_timeout_genius_sec
        elif mode == "smart":
            timeout = self._settings.nats_timeout_smart_sec
        else:
            timeout = self._settings.nats_timeout_fast_sec
        msg = await sub.next_msg(timeout=timeout)
        await sub.unsubscribe()
        return json.loads(msg.data.decode())

    async def _ensure_stream(self) -> None:
        assert self._js is not None
        try:
            await self._js.stream_info(self._settings.nats_stream)
        except NotFoundError:
            await self._js.add_stream(
                name=self._settings.nats_stream,
                subjects=[self._settings.nats_subject],
                retention="workqueue",
                max_msgs=10000,
                max_bytes=50 * 1024 * 1024,
            )

    async def _worker_loop(self) -> None:
        assert self._js is not None
        sub = await self._js.pull_subscribe(self._settings.nats_subject, durable="atlasbot-worker")
        while True:
            try:
                msgs = await sub.fetch(1, timeout=1)
            except Exception:
                await asyncio.sleep(0.2)
                continue
            for msg in msgs:
                await self._handle_message(msg)

    async def _handle_message(self, msg) -> None:
        try:
            envelope = json.loads(msg.data.decode())
        except Exception:
            await msg.ack()
            return
        payload = envelope.get("payload", envelope)
        reply = envelope.get("reply") or msg.reply
        try:
            result = await self._handler(payload)
            if reply and self._nc:
                await self._nc.publish(reply, json.dumps(result).encode())
        except Exception as exc:
            log.warning("queue handler failed", extra={"extra": {"error": str(exc)}})
        finally:
            await msg.ack()
