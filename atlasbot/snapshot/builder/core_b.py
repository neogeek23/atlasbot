from __future__ import annotations

from typing import Any

from .core_a import _node_usage_top

def _build_hottest(metrics: dict[str, Any]) -> dict[str, Any]:
    node_usage = metrics.get("node_usage") if isinstance(metrics.get("node_usage"), dict) else {}
    hottest: dict[str, Any] = {}
    for key in ("cpu", "ram", "net", "io", "disk"):
        top = _node_usage_top(node_usage.get(key, []))
        if top:
            hottest[key] = top
    if not hottest:
        return {}
    return {"hottest": hottest}


def _build_pvc(metrics: dict[str, Any]) -> dict[str, Any]:
    pvc_usage = metrics.get("pvc_usage_top") if isinstance(metrics.get("pvc_usage_top"), list) else []
    if not pvc_usage:
        return {}
    return {"pvc_usage_top": pvc_usage}


def _build_namespace_capacity(metrics: dict[str, Any]) -> dict[str, Any]:
    capacity = metrics.get("namespace_capacity")
    if not isinstance(capacity, list) or not capacity:
        return {}
    return {"namespace_capacity": capacity}


def _build_namespace_capacity_summary(metrics: dict[str, Any]) -> dict[str, Any]:
    summary = metrics.get("namespace_capacity_summary")
    if not isinstance(summary, dict) or not summary:
        return {}
    return {"namespace_capacity_summary": summary}


def _build_node_load_summary(metrics: dict[str, Any]) -> dict[str, Any]:
    summary = metrics.get("node_load_summary")
    if not isinstance(summary, dict) or not summary:
        return {}
    return {"node_load_summary": summary}


def _build_workloads(snapshot: dict[str, Any]) -> dict[str, Any]:
    workloads = snapshot.get("workloads") if isinstance(snapshot.get("workloads"), list) else []
    return {"workloads": workloads}


def _build_flux(snapshot: dict[str, Any]) -> dict[str, Any]:
    flux = snapshot.get("flux") if isinstance(snapshot.get("flux"), dict) else {}
    return {"flux": flux}


__all__ = [name for name in globals() if not name.startswith("__")]
