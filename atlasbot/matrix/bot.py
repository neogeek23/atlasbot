import asyncio
import logging
import time
from typing import Any
from urllib.parse import quote

import httpx

from atlasbot.config import Settings
from collections.abc import Awaitable, Callable

from atlasbot.engine.answerer import AnswerEngine, AnswerResult

log = logging.getLogger(__name__)


class MatrixClient:
    def __init__(self, settings: Settings) -> None:
        self._settings = settings

    async def login(self) -> str:
        payload = {
            "type": "m.login.password",
            "identifier": {"type": "m.id.user", "user": self._settings.bot_user},
            "password": self._settings.bot_pass,
        }
        url = f"{self._settings.auth_base}/_matrix/client/v3/login"
        async with httpx.AsyncClient(timeout=15.0) as client:
            resp = await client.post(url, json=payload)
            resp.raise_for_status()
            data = resp.json()
        return data.get("access_token", "")

    async def resolve_room(self, token: str) -> str:
        alias = quote(self._settings.room_alias, safe="")
        url = f"{self._settings.matrix_base}/_matrix/client/v3/directory/room/{alias}"
        headers = {"Authorization": f"Bearer {token}"}
        async with httpx.AsyncClient(timeout=15.0) as client:
            try:
                resp = await client.get(url, headers=headers)
                resp.raise_for_status()
                data = resp.json()
            except httpx.HTTPError as exc:
                log.warning(
                    "matrix resolve_room failed",
                    extra={"extra": {"error": str(exc), "alias": self._settings.room_alias}},
                )
                return ""
        return data.get("room_id", "")

    async def join_room(self, token: str, room_id: str) -> None:
        url = f"{self._settings.matrix_base}/_matrix/client/v3/rooms/{room_id}/join"
        headers = {"Authorization": f"Bearer {token}"}
        async with httpx.AsyncClient(timeout=15.0) as client:
            await client.post(url, headers=headers)

    async def send_message(self, token: str, room_id: str, text: str) -> None:
        url = f"{self._settings.matrix_base}/_matrix/client/v3/rooms/{room_id}/send/m.room.message"
        headers = {"Authorization": f"Bearer {token}"}
        payload = {"msgtype": "m.text", "body": text}
        async with httpx.AsyncClient(timeout=15.0) as client:
            await client.post(url, json=payload, headers=headers)

    async def sync(self, token: str, since: str | None) -> dict[str, Any]:
        base = f"{self._settings.matrix_base}/_matrix/client/v3/sync"
        params = {"timeout": 30000}
        if since:
            params["since"] = since
        headers = {"Authorization": f"Bearer {token}"}
        async with httpx.AsyncClient(timeout=40.0) as client:
            resp = await client.get(base, headers=headers, params=params)
            resp.raise_for_status()
            return resp.json()


class MatrixBot:
    def __init__(
        self,
        settings: Settings,
        engine: AnswerEngine,
        answer_handler: Callable[[str, str, Callable[[str, str], None] | None], Awaitable[AnswerResult]] | None = None,
    ) -> None:
        self._settings = settings
        self._engine = engine
        self._client = MatrixClient(settings)
        self._answer_handler = answer_handler

    async def run(self) -> None:
        while True:
            try:
                token = await self._client.login()
                room_id = await self._client.resolve_room(token)
                if room_id:
                    await self._client.join_room(token, room_id)
                await self._sync_loop(token)
            except Exception as exc:
                log.warning("matrix bootstrap failed", extra={"extra": {"error": str(exc)}})
                await asyncio.sleep(10)

    async def _sync_loop(self, token: str) -> None:
        since = None
        while True:
            try:
                payload = await self._client.sync(token, since)
                since = payload.get("next_batch")
                await self._handle_sync(token, payload)
            except Exception as exc:
                log.warning("matrix sync failed", extra={"extra": {"error": str(exc)}})
                await asyncio.sleep(5)

    async def _handle_sync(self, token: str, payload: dict[str, Any]) -> None:
        rooms = payload.get("rooms") or {}
        joins = rooms.get("join") or {}
        for room_id, room_data in joins.items():
            events = (room_data.get("timeline") or {}).get("events") or []
            for event in events:
                if not isinstance(event, dict):
                    continue
                if event.get("type") != "m.room.message":
                    continue
                content = event.get("content") or {}
                body = content.get("body") or ""
                sender = event.get("sender") or ""
                if sender.endswith(f"/{self._settings.bot_user}") or sender == self._settings.bot_user:
                    continue
                mode, question = _extract_mode(body, self._settings.bot_mentions)
                if not question:
                    continue
                await self._client.send_message(token, room_id, "Thinking…")
                await self._answer_with_heartbeat(token, room_id, question, mode)

    async def _answer_with_heartbeat(self, token: str, room_id: str, question: str, mode: str) -> None:
        latest = {"stage": "", "note": ""}
        stop = asyncio.Event()

        def observer(stage: str, note: str) -> None:
            latest["stage"] = stage
            latest["note"] = note

        async def heartbeat() -> None:
            while not stop.is_set():
                await asyncio.sleep(self._settings.thinking_interval_sec)
                if stop.is_set():
                    break
                note = (latest.get("note") or "thinking").strip()
                snippet = note[:32]
                msg = f"Still thinking ({snippet})…"
                await self._client.send_message(token, room_id, msg)

        task = asyncio.create_task(heartbeat())
        started = time.monotonic()
        try:
            handler = self._answer_handler or (lambda q, m, obs: self._engine.answer(q, mode=m, observer=obs))
            result = await handler(question, mode, observer)
            elapsed = time.monotonic() - started
            await self._client.send_message(token, room_id, result.reply)
            log.info(
                "matrix_answer",
                extra={
                    "extra": {
                        "mode": mode,
                        "seconds": round(elapsed, 2),
                        "scores": result.scores.__dict__,
                    }
                },
            )
        finally:
            stop.set()
            task.cancel()


def _extract_mode(body: str, mentions: tuple[str, ...]) -> tuple[str, str]:
    lower = body.lower()
    for mention in mentions:
        if mention and mention.lower() in lower:
            mode = "quick"
            if "atlas-smart" in lower or "smart" in lower:
                mode = "smart"
            if "atlas-quick" in lower or "quick" in lower:
                mode = "quick"
            cleaned = body
            for tag in mentions:
                cleaned = cleaned.replace(tag, "")
                cleaned = cleaned.replace(tag.capitalize(), "")
            return mode, cleaned.strip()
    return ("", "")
