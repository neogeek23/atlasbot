from __future__ import annotations

import json
import re
from collections.abc import Callable
from typing import Any

from atlasbot.llm import prompts

from ._base import *
from .common import *
from .post import *
from .post_ext import *
from .retrieval import *
from .spine import *


async def finalize_answer(  # noqa: C901
    *,
    engine: Any,
    call_llm: Callable[..., Any],
    normalized: str,
    subanswers: list[str],
    context: str,
    classify: dict[str, Any],
    plan: ModePlan,
    summary: dict[str, Any],
    summary_lines: list[str],
    metric_facts: list[str],
    key_facts: list[str],
    facts_used: list[str],
    allowed_nodes: list[str],
    allowed_namespaces: list[str],
    runbook_paths: list[str],
    lowered_question: str,
    force_metric: bool,
    keyword_tokens: list[str],
    question_tokens: list[str],
    snapshot_context: str,
    observer: Callable[[str, str], None] | None,
    mode: str,
    metric_keys: list[str] | None = None,
) -> tuple[str, AnswerScores, list[ClaimItem]]:
    """Synthesize and post-process the final answer."""

    reply = await engine._synthesize_answer(normalized, subanswers, context, classify, plan, call_llm)

    unknown_nodes = _find_unknown_nodes(reply, allowed_nodes)
    unknown_namespaces = _find_unknown_namespaces(reply, allowed_namespaces)
    runbook_fix = _needs_runbook_fix(reply, runbook_paths)
    runbook_needed = _needs_runbook_reference(normalized, runbook_paths, reply)
    needs_evidence = _needs_evidence_fix(reply, classify)
    hardware_terms = ("rpi", "raspberry", "jetson", "amd64", "arm64", "hardware")
    hardware_line = _line_starting_with(summary_lines, "hardware_nodes:")
    if any(term in lowered_question for term in hardware_terms) and hardware_line:
        needs_evidence = True
    if metric_facts and (classify.get("question_type") in {"metric", "diagnostic"} or force_metric) and not _reply_matches_metric_facts(reply, metric_facts, _merge_tokens(keyword_tokens, question_tokens)):
        needs_evidence = True
    if classify.get("question_type") in {"open_ended", "planning"} and metric_facts:
        needs_evidence = True
    resolved_runbook = None
    if runbook_paths and (runbook_fix or runbook_needed):
        resolver_prompt = prompts.RUNBOOK_SELECT_PROMPT + "\nQuestion: " + normalized
        resolver_raw = await call_llm(prompts.RUNBOOK_SELECT_SYSTEM, resolver_prompt, context="AllowedRunbooks:\n" + "\n".join(runbook_paths), model=plan.fast_model, tag="runbook_select")
        resolver = _parse_json_block(resolver_raw, fallback={})
        candidate = resolver.get("path") if isinstance(resolver.get("path"), str) else None
        if candidate and candidate in runbook_paths:
            resolved_runbook = candidate

    if (snapshot_context and needs_evidence) or unknown_nodes or unknown_namespaces or runbook_fix or runbook_needed:
        if observer:
            observer("evidence_fix", "repairing missing evidence")
        extra_bits = []
        if unknown_nodes:
            extra_bits.append("UnknownNodes: " + ", ".join(sorted(unknown_nodes)))
        if unknown_namespaces:
            extra_bits.append("UnknownNamespaces: " + ", ".join(sorted(unknown_namespaces)))
        if runbook_paths:
            extra_bits.append("AllowedRunbooks: " + ", ".join(runbook_paths))
        if resolved_runbook:
            extra_bits.append("ResolvedRunbook: " + resolved_runbook)
        if metric_facts:
            extra_bits.append("MustUseFacts: " + "; ".join(metric_facts[:4]))
        if hardware_line:
            extra_bits.append("HardwareNodes: " + hardware_line)
        if allowed_nodes:
            extra_bits.append("AllowedNodes: " + ", ".join(allowed_nodes))
        if allowed_namespaces:
            extra_bits.append("AllowedNamespaces: " + ", ".join(allowed_namespaces))
        fix_prompt = prompts.EVIDENCE_FIX_PROMPT + "\nQuestion: " + normalized + "\nDraft: " + reply + ("\n" + "\n".join(extra_bits) if extra_bits else "")
        reply = await call_llm(prompts.EVIDENCE_FIX_SYSTEM, fix_prompt, context=context, model=plan.model, tag="evidence_fix")
        if metric_facts and not _reply_matches_metric_facts(reply, metric_facts, _merge_tokens(keyword_tokens, question_tokens)):
            enforce_prompt = prompts.EVIDENCE_FIX_PROMPT + "\nQuestion: " + normalized + "\nDraft: " + reply + "\nMustIncludeFacts: " + "; ".join(metric_facts[:6]) + "\nInstruction: The answer must include all MustIncludeFacts items."
            reply = await call_llm(prompts.EVIDENCE_FIX_SYSTEM, enforce_prompt, context=context, model=plan.model, tag="evidence_fix_enforce")

    if metric_facts and not _reply_matches_metric_facts(reply, metric_facts, _merge_tokens(keyword_tokens, question_tokens)):
        direct_candidates = _lines_for_metric_keys(summary_lines, metric_keys, max_lines=plan.max_subquestions * 3) if 'metric_keys' in locals() and metric_keys else summary_lines
        direct_line = _select_metric_line(direct_candidates, normalized, _merge_tokens(keyword_tokens, question_tokens))
        if direct_line:
            direct_prompt = f"Question: {normalized}\nFact: {direct_line}\nAnswer using the fact."
            reply = await call_llm(prompts.ANSWER_SYSTEM, direct_prompt, context="", model=plan.fast_model, tag="metric_direct")
            if (mode == "quick" and any(term in normalized.lower() for term in ("how many", "count", "total"))) or not _reply_matches_metric_facts(reply, [direct_line], _merge_tokens(keyword_tokens, question_tokens)):
                reply = _format_direct_metric_line(direct_line)

    if "raspberry" in lowered_question and "not" in lowered_question:
        non_rpi = _non_rpi_nodes(summary)
        if non_rpi:
            reply = _format_hardware_groups(non_rpi, "Non-Raspberry Pi nodes")
        if unknown_nodes or unknown_namespaces:
            refreshed_nodes = _find_unknown_nodes(reply, allowed_nodes)
            refreshed_namespaces = _find_unknown_namespaces(reply, allowed_namespaces)
            if refreshed_nodes or refreshed_namespaces:
                reply = _strip_unknown_entities(reply, refreshed_nodes, refreshed_namespaces)
        if runbook_paths and resolved_runbook and _needs_runbook_reference(normalized, runbook_paths, reply):
            if observer:
                observer("runbook_enforce", "enforcing runbook path")
            enforce_prompt = prompts.RUNBOOK_ENFORCE_PROMPT.format(path=resolved_runbook)
            reply = await call_llm(prompts.RUNBOOK_ENFORCE_SYSTEM, enforce_prompt + "\nAnswer: " + reply, context=context, model=plan.model, tag="runbook_enforce")
        if runbook_paths:
            invalid = [token for token in re.findall(r"runbooks/[A-Za-z0-9._-]+", reply) if token.lower() not in {p.lower() for p in runbook_paths}]
            if invalid:
                if observer:
                    observer("runbook_enforce", "replacing invalid runbook path")
                resolver_prompt = prompts.RUNBOOK_SELECT_PROMPT + "\nQuestion: " + normalized
                resolver_raw = await call_llm(prompts.RUNBOOK_SELECT_SYSTEM, resolver_prompt, context="AllowedRunbooks:\n" + "\n".join(runbook_paths), model=plan.fast_model, tag="runbook_select")
                resolver = _parse_json_block(resolver_raw, fallback={})
                candidate = resolver.get("path") if isinstance(resolver.get("path"), str) else None
                if not (candidate and candidate in runbook_paths):
                    candidate = _best_runbook_match(invalid[0], runbook_paths)
                if candidate and candidate in runbook_paths:
                    enforce_prompt = prompts.RUNBOOK_ENFORCE_PROMPT.format(path=candidate)
                    reply = await call_llm(prompts.RUNBOOK_ENFORCE_SYSTEM, enforce_prompt + "\nAnswer: " + reply, context=context, model=plan.model, tag="runbook_enforce")
        reply = _strip_unknown_entities(reply, unknown_nodes, unknown_namespaces)

    if facts_used and _needs_evidence_guard(reply, facts_used):
        if observer:
            observer("evidence_guard", "tightening unsupported claims")
        use_guard = True
        if mode in {"smart", "genius"}:
            decision = await _contradiction_decision(ContradictionContext(call_llm, normalized, reply, facts_used, plan), attempts=3 if mode == "genius" else 1)
            use_guard = decision.get("use_facts", True)
        if use_guard:
            guard_prompt = prompts.EVIDENCE_GUARD_PROMPT + "\nQuestion: " + normalized + "\nDraft: " + reply + "\nFactsUsed:\n" + "\n".join(facts_used)
            reply = await call_llm(prompts.EVIDENCE_GUARD_SYSTEM, guard_prompt, context=context, model=plan.model, tag="evidence_guard")

    if _needs_focus_fix(normalized, reply, classify):
        if observer:
            observer("focus_fix", "tightening answer")
        reply = await call_llm(prompts.EVIDENCE_FIX_SYSTEM, prompts.FOCUS_FIX_PROMPT + "\nQuestion: " + normalized + "\nDraft: " + reply, context=context, model=plan.model, tag="focus_fix")
        if not metric_facts or not _has_keyword_overlap(metric_facts, keyword_tokens):
            best_line = _best_keyword_line(summary_lines, keyword_tokens)
            if best_line:
                reply = f"Latest metrics: {best_line}."
    if (classify.get("question_type") in {"metric", "diagnostic"} or force_metric) and metric_facts:
        best_line = None
        lowered_keywords = [kw.lower() for kw in keyword_tokens if kw]
        for line in metric_facts:
            if any(kw in line.lower() for kw in lowered_keywords):
                best_line = line
                break
        best_line = best_line or metric_facts[0]
        reply_numbers = set(re.findall(r"\d+(?:\.\d+)?", reply))
        fact_numbers = set(re.findall(r"\d+(?:\.\d+)?", " ".join(metric_facts)))
        if not reply_numbers or (fact_numbers and not (reply_numbers & fact_numbers)):
            reply = f"Latest metrics: {best_line}."

    if _should_use_insight_guard(classify):
        if observer:
            observer("insight_guard", "checking for concrete signals")
        reply = await _apply_insight_guard(InsightGuardInput(question=normalized, reply=reply, classify=classify, context=context, plan=plan, call_llm=call_llm, facts=metric_facts or key_facts))

    if plan.use_critic:
        if observer:
            observer("critic", "reviewing")
        critic_prompt = prompts.CRITIC_PROMPT + "\nQuestion: " + normalized + "\nAnswer: " + reply
        critic_raw = await call_llm(prompts.CRITIC_SYSTEM, critic_prompt, context=context, model=plan.model, tag="critic")
        critic = _parse_json_block(critic_raw, fallback={})
        if critic.get("issues"):
            revise_prompt = prompts.REVISION_PROMPT + "\nQuestion: " + normalized + "\nDraft: " + reply + "\nCritique: " + json.dumps(critic)
            reply = await call_llm(prompts.REVISION_SYSTEM, revise_prompt, context=context, model=plan.model, tag="revise")

    if plan.use_gap:
        if observer:
            observer("gap", "checking gaps")
        gap_prompt = prompts.EVIDENCE_GAP_PROMPT + "\nQuestion: " + normalized + "\nAnswer: " + reply
        gap_raw = await call_llm(prompts.GAP_SYSTEM, gap_prompt, context=context, model=plan.fast_model, tag="gap")
        gap = _parse_json_block(gap_raw, fallback={})
        note = str(gap.get("note") or "").strip()
        if note:
            reply = f"{reply}\n\n{note}"

    reply = await engine._dedup_reply(reply, plan, call_llm, tag="dedup")
    scores = await engine._score_answer(normalized, reply, plan, call_llm)
    claims = await engine._extract_claims(normalized, reply, summary, facts_used, call_llm)
    return reply, scores, claims
