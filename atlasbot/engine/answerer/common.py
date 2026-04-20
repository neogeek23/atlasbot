from __future__ import annotations

import json
import time
from collections.abc import Awaitable, Callable
from typing import Any

from atlasbot.config import Settings
from atlasbot.llm import prompts
from atlasbot.llm.client import parse_json

from ._base import *
from .factsheet import *
from .post import *
from .post_ext import *
from .retrieval import _gather_limited
from .retrieval_ext import *
from .spine import *


def _strip_followup_meta(reply: str) -> str:
    cleaned = reply.strip()
    if not cleaned:
        return cleaned
    prefixes = [
        "The draft is correct based on the provided context.",
        "The draft is correct based on the context.",
        "The draft is correct based on the provided evidence.",
        "The draft is correct.",
        "Based on the provided context,",
        "Based on the context,",
        "Based on the provided evidence,",
    ]
    for prefix in prefixes:
        if cleaned.lower().startswith(prefix.lower()):
            cleaned = cleaned[len(prefix) :].lstrip(" .")
            break
    return cleaned


def _build_meta(
    mode: str,
    call_count: int,
    call_cap: int,
    limit_hit: bool,
    time_budget_hit: bool,
    time_budget_sec: float,
    classify: dict[str, Any],
    tool_hint: dict[str, Any] | None,
    started: float,
) -> dict[str, Any]:
    return {
        "mode": mode,
        "llm_calls": call_count,
        "llm_limit": call_cap,
        "llm_limit_hit": limit_hit,
        "time_budget_sec": time_budget_sec,
        "time_budget_hit": time_budget_hit,
        "classify": classify,
        "tool_hint": tool_hint,
        "elapsed_sec": round(time.monotonic() - started, 2),
    }


def _debug_pipeline_log(settings: Settings, name: str, payload: Any) -> None:
    """Write a structured debug event when pipeline tracing is enabled."""

    if not settings.debug_pipeline:
        return
    log.info("atlasbot_debug", extra={"extra": {"name": name, "payload": payload}})


def _mode_plan(settings: Settings, mode: str) -> ModePlan:
    if mode == "genius":
        return ModePlan(
            model=settings.ollama_model_genius,
            fast_model=settings.ollama_model_fast,
            max_subquestions=6,
            chunk_lines=6,
            chunk_top=10,
            chunk_group=4,
            kb_max_chars=200000,
            kb_max_files=200,
            use_raw_snapshot=True,
            parallelism=4,
            score_retries=3,
            use_deep_retrieval=True,
            use_tool=True,
            use_critic=True,
            use_gap=True,
            use_scores=True,
            drafts=2,
            metric_retries=3,
            subanswer_retries=3,
        )
    if mode == "smart":
        return ModePlan(
            model=settings.ollama_model_smart,
            fast_model=settings.ollama_model_fast,
            max_subquestions=4,
            chunk_lines=8,
            chunk_top=8,
            chunk_group=4,
            kb_max_chars=3000,
            kb_max_files=12,
            use_raw_snapshot=False,
            parallelism=2,
            score_retries=2,
            use_deep_retrieval=True,
            use_tool=True,
            use_critic=True,
            use_gap=True,
            use_scores=True,
            drafts=1,
            metric_retries=2,
            subanswer_retries=2,
        )
    return ModePlan(
        model=settings.ollama_model_fast,
        fast_model=settings.ollama_model_fast,
        max_subquestions=1,
        chunk_lines=16,
        chunk_top=3,
        chunk_group=5,
        kb_max_chars=800,
        kb_max_files=4,
        use_raw_snapshot=False,
        parallelism=1,
        score_retries=1,
        use_deep_retrieval=False,
        use_tool=False,
        use_critic=False,
        use_gap=False,
        use_scores=False,
        drafts=1,
        metric_retries=1,
        subanswer_retries=1,
    )


def _llm_call_limit(settings: Settings, mode: str) -> int:
    if mode == "genius":
        return settings.genius_llm_calls_max
    if mode == "smart":
        return settings.smart_llm_calls_max
    return settings.fast_llm_calls_max


def _mode_time_budget(settings: Settings, mode: str) -> float:
    if mode == "genius":
        return max(0.0, settings.genius_time_budget_sec)
    if mode == "smart":
        return max(0.0, settings.smart_time_budget_sec)
    return max(0.0, settings.quick_time_budget_sec)


def _select_subquestions(parts: list[dict[str, Any]], fallback: str, limit: int) -> list[str]:
    if not parts:
        return [fallback]
    ranked = []
    for entry in parts:
        if not isinstance(entry, dict):
            continue
        question = str(entry.get("question") or "").strip()
        if not question:
            continue
        priority = entry.get("priority")
        try:
            weight = float(priority)
        except (TypeError, ValueError):
            weight = 1.0
        ranked.append((weight, question))
    ranked.sort(key=lambda item: item[0], reverse=True)
    questions = [item[1] for item in ranked][:limit]
    return questions or [fallback]


def _chunk_lines(lines: list[str], lines_per_chunk: int) -> list[dict[str, Any]]:
    chunks: list[dict[str, Any]] = []
    if not lines:
        return chunks
    for idx in range(0, len(lines), lines_per_chunk):
        chunk_lines = lines[idx : idx + lines_per_chunk]
        text = "\n".join(chunk_lines)
        summary = " | ".join(chunk_lines[:4])
        chunks.append({"id": f"c{idx//lines_per_chunk}", "text": text, "summary": summary})
    return chunks


def _raw_snapshot_chunks(snapshot: dict[str, Any] | None) -> list[dict[str, Any]]:
    if not isinstance(snapshot, dict) or not snapshot:
        return []
    chunks: list[dict[str, Any]] = []
    for key, value in snapshot.items():
        try:
            payload = json.dumps({key: value}, indent=2)
        except Exception:
            continue
        summary = f"raw:{key}"
        chunks.append({"id": f"r{key}", "text": payload, "summary": summary})
    return chunks


def _build_chunk_groups(chunks: list[dict[str, Any]], group_size: int) -> list[list[dict[str, Any]]]:
    groups: list[list[dict[str, Any]]] = []
    group: list[dict[str, Any]] = []
    for chunk in chunks:
        group.append({"id": chunk["id"], "summary": chunk["summary"]})
        if len(group) >= group_size:
            groups.append(group)
            group = []
    if group:
        groups.append(group)
    return groups


async def _score_chunks(
    call_llm: Callable[..., Any],
    chunks: list[dict[str, Any]],
    question: str,
    sub_questions: list[str],
    plan: ModePlan,
) -> dict[str, float]:
    scores: dict[str, float] = {chunk["id"]: 0.0 for chunk in chunks}
    if not chunks:
        return scores
    groups = _build_chunk_groups(chunks, plan.chunk_group)
    ctx = ScoreContext(
        question=question,
        sub_questions=sub_questions,
        retries=max(1, plan.score_retries),
        parallelism=plan.parallelism,
        select_best=plan.score_retries > 1,
        fast_model=plan.fast_model,
    )
    if ctx.parallelism <= 1 or len(groups) * ctx.retries <= 1:
        return await _score_groups_serial(call_llm, groups, ctx)
    return await _score_groups_parallel(call_llm, groups, ctx)


async def _score_groups_serial(
    call_llm: Callable[..., Any],
    groups: list[list[dict[str, Any]]],
    ctx: ScoreContext,
) -> dict[str, float]:
    scores: dict[str, float] = {}
    for grp in groups:
        runs = [await _score_chunk_group(call_llm, grp, ctx.question, ctx.sub_questions) for _ in range(ctx.retries)]
        if ctx.select_best and len(runs) > 1:
            best = await _select_best_score_run(call_llm, grp, runs, ctx)
            scores.update(best)
        else:
            scores.update(_merge_score_runs(runs))
    return scores


async def _score_groups_parallel(
    call_llm: Callable[..., Any],
    groups: list[list[dict[str, Any]]],
    ctx: ScoreContext,
) -> dict[str, float]:
    coros: list[Awaitable[tuple[int, dict[str, float]]]] = []
    for idx, grp in enumerate(groups):
        for _ in range(ctx.retries):
            coros.append(_score_chunk_group_run(call_llm, idx, grp, ctx.question, ctx.sub_questions))
    results = await _gather_limited(coros, ctx.parallelism)
    grouped: dict[int, list[dict[str, float]]] = {}
    for idx, result in results:
        grouped.setdefault(idx, []).append(result)
    scores: dict[str, float] = {}
    for idx, runs in grouped.items():
        if ctx.select_best and len(runs) > 1:
            group = groups[idx]
            best = await _select_best_score_run(call_llm, group, runs, ctx)
            scores.update(best)
        else:
            scores.update(_merge_score_runs(runs))
    return scores


async def _score_chunk_group(
    call_llm: Callable[..., Any],
    group: list[dict[str, Any]],
    question: str,
    sub_questions: list[str],
) -> dict[str, float]:
    prompt = (
        prompts.CHUNK_SCORE_PROMPT
        + "\nQuestion: "
        + question
        + "\nSubQuestions: "
        + json.dumps(sub_questions)
        + "\nChunks: "
        + json.dumps(group)
    )
    raw = await call_llm(prompts.RETRIEVER_SYSTEM, prompt, model=None, tag="chunk_score")
    data = _parse_json_list(raw)
    scored: dict[str, float] = {}
    for entry in data:
        if not isinstance(entry, dict):
            continue
        cid = str(entry.get("id") or "").strip()
        if not cid:
            continue
        try:
            score = float(entry.get("score") or 0)
        except (TypeError, ValueError):
            score = 0.0
        scored[cid] = score
    return scored


async def _score_chunk_group_run(
    call_llm: Callable[..., Any],
    idx: int,
    group: list[dict[str, Any]],
    question: str,
    sub_questions: list[str],
) -> tuple[int, dict[str, float]]:
    return idx, await _score_chunk_group(call_llm, group, question, sub_questions)


def _merge_score_runs(runs: list[dict[str, float]]) -> dict[str, float]:
    if not runs:
        return {}
    totals: dict[str, float] = {}
    counts: dict[str, int] = {}
    for run in runs:
        for key, value in run.items():
            totals[key] = totals.get(key, 0.0) + float(value)
            counts[key] = counts.get(key, 0) + 1
    return {key: totals[key] / counts[key] for key in totals}


async def _select_best_score_run(
    call_llm: Callable[..., Any],
    group: list[dict[str, Any]],
    runs: list[dict[str, float]],
    ctx: ScoreContext,
) -> dict[str, float]:
    if not runs:
        return {}
    prompt = (
        prompts.RETRIEVER_SELECT_PROMPT
        + "\nQuestion: "
        + ctx.question
        + "\nSubQuestions: "
        + json.dumps(ctx.sub_questions)
        + "\nChunks: "
        + json.dumps(group)
        + "\nRuns: "
        + json.dumps(runs)
    )
    raw = await call_llm(prompts.RETRIEVER_SELECT_SYSTEM, prompt, model=ctx.fast_model, tag="chunk_select")
    data = parse_json(raw)
    idx = 0
    if isinstance(data, dict):
        try:
            idx = int(data.get("selected_index") or 0)
        except (TypeError, ValueError):
            idx = 0
    if idx < 0 or idx >= len(runs):
        idx = 0
    return runs[idx]


def _keyword_hits(
    ranked: list[dict[str, Any]],
    head: dict[str, Any],
    keywords: list[str] | None,
) -> list[dict[str, Any]]:
    if not keywords:
        return []
    lowered = [kw.lower() for kw in keywords if isinstance(kw, str) and kw.strip()]
    if not lowered:
        return []
    hits: list[dict[str, Any]] = []
    for item in ranked:
        if item is head:
            continue
        text = str(item.get("text") or "").lower()
        if any(kw in text for kw in lowered):
            hits.append(item)
    return hits


def _select_chunks(
    chunks: list[dict[str, Any]],
    scores: dict[str, float],
    plan: ModePlan,
    keywords: list[str] | None = None,
    must_ids: list[str] | None = None,
) -> list[dict[str, Any]]:
    if not chunks:
        return []
    ranked = sorted(chunks, key=lambda item: scores.get(item["id"], 0.0), reverse=True)
    selected: list[dict[str, Any]] = [chunks[0]]
    if _append_must_chunks(chunks, selected, must_ids, plan.chunk_top):
        return selected
    if _append_keyword_chunks(ranked, selected, keywords, plan.chunk_top):
        return selected
    _append_ranked_chunks(ranked, selected, plan.chunk_top)
    return selected


def _append_must_chunks(
    chunks: list[dict[str, Any]],
    selected: list[dict[str, Any]],
    must_ids: list[str] | None,
    limit: int,
) -> bool:
    if not must_ids:
        return False
    id_map = {item["id"]: item for item in chunks}
    for cid in must_ids:
        item = id_map.get(cid)
        if item and item not in selected:
            selected.append(item)
            if len(selected) >= limit:
                return True
    return False


def _append_keyword_chunks(
    ranked: list[dict[str, Any]],
    selected: list[dict[str, Any]],
    keywords: list[str] | None,
    limit: int,
) -> bool:
    if not ranked:
        return False
    head = ranked[0]
    for item in _keyword_hits(ranked, head, keywords):
        if item not in selected:
            selected.append(item)
            if len(selected) >= limit:
                return True
    return False


def _append_ranked_chunks(
    ranked: list[dict[str, Any]],
    selected: list[dict[str, Any]],
    limit: int,
) -> None:
    for item in ranked:
        if len(selected) >= limit:
            break
        if item not in selected:
            selected.append(item)


def _format_runbooks(runbooks: list[str]) -> str:
    if not runbooks:
        return ""
    return "Relevant runbooks:\n" + "\n".join([f"- {item}" for item in runbooks])


__all__ = [name for name in globals() if name.startswith("_") and not name.startswith("__")]
