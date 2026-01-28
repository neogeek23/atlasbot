import logging
import time
from typing import Any

import httpx

from atlasbot.config import Settings

log = logging.getLogger(__name__)


class SnapshotProvider:
    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._cache: dict[str, Any] = {}
        self._cache_ts = 0.0

    def _cache_valid(self) -> bool:
        return time.monotonic() - self._cache_ts < max(5, self._settings.snapshot_ttl_sec)

    def get(self) -> dict[str, Any] | None:
        if self._cache and self._cache_valid():
            return self._cache
        if not self._settings.ariadne_state_url:
            return self._cache or None
        headers = {}
        if self._settings.ariadne_state_token:
            headers["x-internal-token"] = self._settings.ariadne_state_token
        try:
            resp = httpx.get(self._settings.ariadne_state_url, headers=headers, timeout=10.0)
            resp.raise_for_status()
            payload = resp.json()
            if isinstance(payload, dict):
                self._cache = payload
                self._cache_ts = time.monotonic()
                return payload
        except Exception as exc:
            log.warning("snapshot fetch failed", extra={"extra": {"error": str(exc)}})
        return self._cache or None


def _node_usage_top(series: list[dict[str, Any]]) -> dict[str, Any] | None:
    best = None
    for entry in series or []:
        if not isinstance(entry, dict):
            continue
        node = entry.get("node")
        value = entry.get("value")
        try:
            numeric = float(value)
        except (TypeError, ValueError):
            continue
        if best is None or numeric > best["value"]:
            best = {"node": node, "value": numeric}
    return best


def build_summary(snapshot: dict[str, Any] | None) -> dict[str, Any]:
    if not snapshot:
        return {}
    nodes_detail = _nodes_detail(snapshot)
    metrics = _metrics(snapshot)
    summary: dict[str, Any] = {}

    summary.update(_build_nodes(snapshot))
    summary.update(_build_hardware(nodes_detail))
    summary.update(_build_pods(metrics))
    summary.update(_build_postgres(metrics))
    summary.update(_build_hottest(metrics))
    summary.update(_build_workloads(snapshot))
    summary.update(_build_flux(snapshot))
    return summary


def _nodes_detail(snapshot: dict[str, Any]) -> list[dict[str, Any]]:
    items = snapshot.get("nodes_detail")
    return items if isinstance(items, list) else []


def _metrics(snapshot: dict[str, Any]) -> dict[str, Any]:
    metrics = snapshot.get("metrics")
    return metrics if isinstance(metrics, dict) else {}


def _build_nodes(snapshot: dict[str, Any]) -> dict[str, Any]:
    nodes_summary = snapshot.get("nodes_summary") if isinstance(snapshot.get("nodes_summary"), dict) else {}
    if not nodes_summary:
        return {}
    return {
        "nodes": {
            "total": nodes_summary.get("total"),
            "ready": nodes_summary.get("ready"),
            "not_ready": nodes_summary.get("not_ready"),
        }
    }


def _build_hardware(nodes_detail: list[dict[str, Any]]) -> dict[str, Any]:
    hardware: dict[str, list[str]] = {}
    for node in nodes_detail or []:
        if not isinstance(node, dict):
            continue
        name = node.get("name")
        hardware_class = node.get("hardware") or "unknown"
        if name:
            hardware.setdefault(hardware_class, []).append(name)
    if not hardware:
        return {}
    return {"hardware": {key: sorted(value) for key, value in hardware.items()}}


def _build_pods(metrics: dict[str, Any]) -> dict[str, Any]:
    pods = {
        "running": metrics.get("pods_running"),
        "pending": metrics.get("pods_pending"),
        "failed": metrics.get("pods_failed"),
        "succeeded": metrics.get("pods_succeeded"),
    }
    if not any(value is not None for value in pods.values()):
        return {}
    return {"pods": pods}


def _build_postgres(metrics: dict[str, Any]) -> dict[str, Any]:
    postgres = metrics.get("postgres_connections") if isinstance(metrics.get("postgres_connections"), dict) else {}
    if not postgres:
        return {}
    return {
        "postgres": {
            "used": postgres.get("used"),
            "max": postgres.get("max"),
            "hottest_db": postgres.get("hottest_db"),
        }
    }


def _build_hottest(metrics: dict[str, Any]) -> dict[str, Any]:
    node_usage = metrics.get("node_usage") if isinstance(metrics.get("node_usage"), dict) else {}
    hottest: dict[str, Any] = {}
    for key in ("cpu", "ram", "net", "io"):
        top = _node_usage_top(node_usage.get(key, []))
        if top:
            hottest[key] = top
    if not hottest:
        return {}
    return {"hottest": hottest}


def _build_workloads(snapshot: dict[str, Any]) -> dict[str, Any]:
    workloads = snapshot.get("workloads") if isinstance(snapshot.get("workloads"), list) else []
    return {"workloads": workloads}


def _build_flux(snapshot: dict[str, Any]) -> dict[str, Any]:
    flux = snapshot.get("flux") if isinstance(snapshot.get("flux"), dict) else {}
    return {"flux": flux}


def _format_float(value: Any) -> str:
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return str(value)
    return f"{numeric:.2f}".rstrip("0").rstrip(".")


def _format_names(names: list[str]) -> str:
    if not names:
        return ""
    return ", ".join(sorted(names))


def summary_text(snapshot: dict[str, Any] | None) -> str:
    summary = build_summary(snapshot)
    if not summary:
        return ""
    lines: list[str] = []

    nodes = summary.get("nodes") if isinstance(summary.get("nodes"), dict) else {}
    if nodes:
        lines.append(
            "nodes: total={total}, ready={ready}, not_ready={not_ready}".format(
                total=nodes.get("total"),
                ready=nodes.get("ready"),
                not_ready=nodes.get("not_ready"),
            )
        )

    hardware = summary.get("hardware") if isinstance(summary.get("hardware"), dict) else {}
    if hardware:
        parts = []
        for key, names in hardware.items():
            if not isinstance(names, list):
                continue
            label = f"{key}={len(names)}"
            name_list = _format_names([str(name) for name in names if name])
            if name_list:
                label = f"{label} ({name_list})"
            parts.append(label)
        if parts:
            lines.append("hardware: " + "; ".join(sorted(parts)))

    pods = summary.get("pods") if isinstance(summary.get("pods"), dict) else {}
    if pods:
        lines.append(
            "pods: running={running}, pending={pending}, failed={failed}, succeeded={succeeded}".format(
                running=pods.get("running"),
                pending=pods.get("pending"),
                failed=pods.get("failed"),
                succeeded=pods.get("succeeded"),
            )
        )

    postgres = summary.get("postgres") if isinstance(summary.get("postgres"), dict) else {}
    if postgres:
        hottest = postgres.get("hottest_db") or ""
        lines.append(
            "postgres: used={used}, max={max}, hottest_db={hottest}".format(
                used=postgres.get("used"),
                max=postgres.get("max"),
                hottest=hottest,
            )
        )

    hottest = summary.get("hottest") if isinstance(summary.get("hottest"), dict) else {}
    if hottest:
        parts = []
        for key, entry in hottest.items():
            if not isinstance(entry, dict):
                continue
            node = entry.get("node")
            value = _format_float(entry.get("value"))
            if node:
                parts.append(f"{key}={node} ({value})")
        if parts:
            lines.append("hottest: " + "; ".join(parts))

    workloads = summary.get("workloads")
    if isinstance(workloads, list) and workloads:
        lines.append(f"workloads: total={len(workloads)}")

    flux = summary.get("flux") if isinstance(summary.get("flux"), dict) else {}
    if flux:
        not_ready = flux.get("not_ready")
        if not_ready is not None:
            lines.append(f"flux_not_ready: {not_ready}")

    return "\n".join(lines)
