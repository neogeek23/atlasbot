import logging
from collections.abc import Awaitable, Callable
from typing import Any

from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel

from atlasbot.config import Settings
from atlasbot.engine.answerer import AnswerResult

log = logging.getLogger(__name__)


class AnswerRequest(BaseModel):
    question: str | None = None
    prompt: str | None = None
    message: str | None = None
    text: str | None = None
    content: str | None = None
    mode: str | None = None
    history: list[dict[str, str]] | None = None
    conversation_id: str | None = None
    snapshot_pin: bool | None = None


class AnswerResponse(BaseModel):
    reply: str


class Api:
    """Expose the answer API and enforce the shared internal token.

    Input:
    - `settings`: runtime configuration, including the optional internal token;
    - `answer_handler`: async adapter that answers a normalized question.

    Output:
    - registers the HTTP routes on `self.app`.
    """

    def __init__(
        self,
        settings: Settings,
        answer_handler: Callable[[str, str, list[dict[str, str]] | None, str | None, bool | None], Awaitable[AnswerResult]],
    ) -> None:
        self._settings = settings
        self._answer_handler = answer_handler
        self.app = FastAPI()
        self._register_routes()

    def _register_routes(self) -> None:
        @self.app.get("/healthz")
        async def health() -> dict[str, Any]:
            return {"ok": True}

        @self.app.post("/v1/answer", response_model=AnswerResponse)
        async def answer(
            payload: AnswerRequest,
            x_internal_token: str | None = Header(default=None, alias="X-Internal-Token"),
        ) -> AnswerResponse:
            if self._settings.internal_token and x_internal_token != self._settings.internal_token:
                raise HTTPException(status_code=401, detail="unauthorized")
            question = _extract_question(payload)
            if not question:
                raise HTTPException(status_code=400, detail="missing question")
            mode = (payload.mode or "quick").strip().lower()
            conversation_id = payload.conversation_id
            result = await self._answer_handler(question, mode, payload.history, conversation_id, payload.snapshot_pin)
            log.info(
                "answer",
                extra={
                    "extra": {
                        "mode": mode,
                        "scores": result.scores.__dict__,
                        "question": question[:80],
                    }
                },
            )
            return AnswerResponse(reply=result.reply)


def _extract_question(payload: AnswerRequest) -> str:
    for field in (payload.question, payload.prompt, payload.message, payload.text, payload.content):
        if field and field.strip():
            return field.strip()
    return ""
