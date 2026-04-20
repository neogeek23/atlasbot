from __future__ import annotations

from typing import Any

from .core_a import _VALUE_PAIR_LEN
from .format_a import *


def _append_longhorn(lines: list[str], summary: dict[str, Any]) -> None:  # noqa: C901
    longhorn = summary.get("longhorn") if isinstance(summary.get("longhorn"), dict) else {}
    if not longhorn:
        return
    total = longhorn.get("total")
    attached = longhorn.get("attached_count")
    detached = longhorn.get("detached_count")
    degraded = longhorn.get("degraded_count")
    by_state = longhorn.get("by_state") if isinstance(longhorn.get("by_state"), dict) else {}
    by_robust = longhorn.get("by_robustness") if isinstance(longhorn.get("by_robustness"), dict) else {}
    if total is not None:
            if attached is None and detached is None and degraded is None:
                unhealthy = longhorn.get("unhealthy_count")
                lines.append(f"longhorn: total={total}, unhealthy={unhealthy if unhealthy is not None else 0}")
            else:
                lines.append(
                    f"longhorn: total={total}, attached={attached if attached is not None else 0}, "
                    f"detached={detached if detached is not None else 0}, "
                    f"degraded={degraded if degraded is not None else 0}"
                )
    if by_state:
        lines.append("longhorn_state: " + _format_kv_map(by_state))
    if by_robust:
        lines.append("longhorn_robustness: " + _format_kv_map(by_robust))
    unhealthy_items = longhorn.get("unhealthy")
    if isinstance(unhealthy_items, list) and unhealthy_items:
        parts = []
        for entry in unhealthy_items[:5]:
            if not isinstance(entry, dict):
                continue
            name = entry.get("name")
            state = entry.get("state")
            robustness = entry.get("robustness")
            if name:
                label = name
                if state or robustness:
                    label = f"{label}({state},{robustness})"
                parts.append(label)
        if parts:
            lines.append("longhorn_unhealthy_top: " + "; ".join(parts))


def _append_namespace_usage(lines: list[str], summary: dict[str, Any]) -> None:
    metrics = summary.get("metrics") if isinstance(summary.get("metrics"), dict) else {}
    cpu_top = metrics.get("namespace_cpu_top") if isinstance(metrics.get("namespace_cpu_top"), list) else []
    mem_top = metrics.get("namespace_mem_top") if isinstance(metrics.get("namespace_mem_top"), list) else []
    if cpu_top:
        parts = []
        for entry in cpu_top:
            metric = entry.get("metric") if isinstance(entry, dict) else {}
            namespace = metric.get("namespace")
            value = entry.get("value")
            if namespace:
                parts.append(f"{namespace}={_format_float(value)}")
        if parts:
            lines.append("namespace_cpu_top: " + "; ".join(parts))
    if mem_top:
        parts = []
        for entry in mem_top:
            metric = entry.get("metric") if isinstance(entry, dict) else {}
            namespace = metric.get("namespace")
            value = entry.get("value")
            if namespace:
                parts.append(f"{namespace}={_format_bytes(value)}")
        if parts:
            lines.append("namespace_mem_top: " + "; ".join(parts))


def _append_namespace_requests(lines: list[str], summary: dict[str, Any]) -> None:
    metrics = summary.get("metrics") if isinstance(summary.get("metrics"), dict) else {}
    cpu_req = metrics.get("namespace_cpu_requests_top") if isinstance(metrics.get("namespace_cpu_requests_top"), list) else []
    mem_req = metrics.get("namespace_mem_requests_top") if isinstance(metrics.get("namespace_mem_requests_top"), list) else []
    if cpu_req:
        parts = []
        for entry in cpu_req:
            metric = entry.get("metric") if isinstance(entry, dict) else {}
            namespace = metric.get("namespace")
            value = entry.get("value")
            if namespace:
                parts.append(f"{namespace}={_format_float(value)}")
        if parts:
            lines.append("namespace_cpu_requests_top: " + "; ".join(parts))
    if mem_req:
        parts = []
        for entry in mem_req:
            metric = entry.get("metric") if isinstance(entry, dict) else {}
            namespace = metric.get("namespace")
            value = entry.get("value")
            if namespace:
                parts.append(f"{namespace}={_format_bytes(value)}")
        if parts:
            lines.append("namespace_mem_requests_top: " + "; ".join(parts))


def _append_namespace_io_net(lines: list[str], summary: dict[str, Any]) -> None:
    metrics = summary.get("metrics") if isinstance(summary.get("metrics"), dict) else {}
    net_top = metrics.get("namespace_net_top") if isinstance(metrics.get("namespace_net_top"), list) else []
    io_top = metrics.get("namespace_io_top") if isinstance(metrics.get("namespace_io_top"), list) else []
    if net_top:
        parts = []
        for entry in net_top:
            metric = entry.get("metric") if isinstance(entry, dict) else {}
            namespace = metric.get("namespace")
            value = entry.get("value")
            if namespace:
                parts.append(f"{namespace}={_format_rate_bytes(value)}")
        if parts:
            lines.append("namespace_net_top: " + "; ".join(parts))
    if io_top:
        parts = []
        for entry in io_top:
            metric = entry.get("metric") if isinstance(entry, dict) else {}
            namespace = metric.get("namespace")
            value = entry.get("value")
            if namespace:
                parts.append(f"{namespace}={_format_rate_bytes(value)}")
        if parts:
            lines.append("namespace_io_top: " + "; ".join(parts))


def _append_pod_usage(lines: list[str], summary: dict[str, Any]) -> None:  # noqa: C901
    metrics = summary.get("metrics") if isinstance(summary.get("metrics"), dict) else {}
    cpu_top = metrics.get("pod_cpu_top") if isinstance(metrics.get("pod_cpu_top"), list) else []
    cpu_top_node = (
        metrics.get("pod_cpu_top_node")
        if isinstance(metrics.get("pod_cpu_top_node"), list)
        else []
    )
    mem_top = metrics.get("pod_mem_top") if isinstance(metrics.get("pod_mem_top"), list) else []
    mem_top_node = (
        metrics.get("pod_mem_top_node")
        if isinstance(metrics.get("pod_mem_top_node"), list)
        else []
    )
    if cpu_top:
        parts = []
        for entry in cpu_top:
            metric = entry.get("metric") if isinstance(entry, dict) else {}
            namespace = metric.get("namespace")
            pod = metric.get("pod")
            value = entry.get("value")
            if namespace and pod and value is not None:
                parts.append(f"{namespace}/{pod}={_format_float(value)}")
        if parts:
            lines.append("pod_cpu_top: " + "; ".join(parts))
    if cpu_top_node:
        parts = []
        for entry in cpu_top_node:
            metric = entry.get("metric") if isinstance(entry, dict) else {}
            namespace = metric.get("namespace")
            pod = metric.get("pod")
            node = metric.get("node")
            value = entry.get("value")
            if namespace and pod and node and value is not None:
                parts.append(f"{node}:{namespace}/{pod}={_format_float(value)}")
        if parts:
            lines.append("pod_cpu_top_node: " + "; ".join(parts))
    if mem_top:
        parts = []
        for entry in mem_top:
            metric = entry.get("metric") if isinstance(entry, dict) else {}
            namespace = metric.get("namespace")
            pod = metric.get("pod")
            value = entry.get("value")
            if namespace and pod and value is not None:
                parts.append(f"{namespace}/{pod}={_format_bytes(value)}")
        if parts:
            lines.append("pod_mem_top: " + "; ".join(parts))
    if mem_top_node:
        parts = []
        for entry in mem_top_node:
            metric = entry.get("metric") if isinstance(entry, dict) else {}
            namespace = metric.get("namespace")
            pod = metric.get("pod")
            node = metric.get("node")
            value = entry.get("value")
            if namespace and pod and node and value is not None:
                parts.append(f"{node}:{namespace}/{pod}={_format_bytes(value)}")
        if parts:
            lines.append("pod_mem_top_node: " + "; ".join(parts))


def _append_restarts(lines: list[str], summary: dict[str, Any]) -> None:
    metrics = summary.get("metrics") if isinstance(summary.get("metrics"), dict) else {}
    top_restarts = metrics.get("top_restarts_1h") or []
    if not isinstance(top_restarts, list) or not top_restarts:
        top_restarts = []
    parts = []
    for entry in top_restarts:
        metric = entry.get("metric") if isinstance(entry, dict) else {}
        value = entry.get("value") if isinstance(entry, dict) else []
        if not isinstance(metric, dict) or not isinstance(value, list) or len(value) < _VALUE_PAIR_LEN:
            continue
        namespace = metric.get("namespace")
        pod = metric.get("pod")
        count = _format_float(value[1])
        if namespace and pod:
            parts.append(f"{namespace}/{pod}={count}")
    if parts:
        lines.append("restarts_1h_top: " + "; ".join(parts))
    else:
        lines.append("restarts_1h_top: none")
    ns_top = metrics.get("restart_namespace_top") or []
    if isinstance(ns_top, list) and ns_top:
        ns_parts = []
        for entry in ns_top:
            metric = entry.get("metric") if isinstance(entry, dict) else {}
            value = entry.get("value")
            namespace = metric.get("namespace") if isinstance(metric, dict) else None
            if namespace and value is not None:
                ns_parts.append(f"{namespace}={_format_float(value)}")
        if ns_parts:
            lines.append("restarts_1h_namespace_top: " + "; ".join(ns_parts))
    else:
        lines.append("restarts_1h_namespace_top: none")


def _append_job_failures(lines: list[str], summary: dict[str, Any]) -> None:
    metrics = summary.get("metrics") if isinstance(summary.get("metrics"), dict) else {}
    failures = metrics.get("job_failures_24h") if isinstance(metrics.get("job_failures_24h"), list) else []
    if not failures:
        return
    parts = []
    for entry in failures:
        metric = entry.get("metric") if isinstance(entry, dict) else {}
        namespace = metric.get("namespace")
        job_name = metric.get("job_name") or metric.get("job")
        value = entry.get("value")
        if namespace and job_name and value is not None:
            parts.append(f"{namespace}/{job_name}={_format_float(value)}")
    if parts:
        lines.append("job_failures_24h: " + "; ".join(parts))


def _append_jobs(lines: list[str], summary: dict[str, Any]) -> None:
    jobs = summary.get("jobs") if isinstance(summary.get("jobs"), dict) else {}
    if not jobs:
        return
    totals_line = _format_jobs_totals(jobs)
    if totals_line:
        lines.append(totals_line)
    failing_line = _format_jobs_failing(jobs)
    if failing_line:
        lines.append(failing_line)
    active_line = _format_jobs_active_oldest(jobs)
    if active_line:
        lines.append(active_line)


def _format_jobs_totals(jobs: dict[str, Any]) -> str:
    totals = jobs.get("totals") if isinstance(jobs.get("totals"), dict) else {}
    if not totals:
        return ""
    return "jobs: total={total}, active={active}, failed={failed}, succeeded={succeeded}".format(
        total=totals.get("total"),
        active=totals.get("active"),
        failed=totals.get("failed"),
        succeeded=totals.get("succeeded"),
    )


def _format_jobs_failing(jobs: dict[str, Any]) -> str:
    failing = jobs.get("failing") if isinstance(jobs.get("failing"), list) else []
    if not failing:
        return ""
    parts = []
    for item in failing[:5]:
        if not isinstance(item, dict):
            continue
        namespace = item.get("namespace")
        name = item.get("job")
        failed = item.get("failed")
        age = item.get("age_hours")
        if namespace and name and failed is not None:
            label = f"{namespace}/{name}={failed}"
            if age is not None:
                label = f"{label} ({_format_float(age)}h)"
            parts.append(label)
    return "jobs_failing_top: " + "; ".join(parts) if parts else ""


def _format_jobs_active_oldest(jobs: dict[str, Any]) -> str:
    active_oldest = jobs.get("active_oldest") if isinstance(jobs.get("active_oldest"), list) else []
    if not active_oldest:
        return ""
    parts = []
    for item in active_oldest[:5]:
        if not isinstance(item, dict):
            continue
        namespace = item.get("namespace")
        name = item.get("job")
        age = item.get("age_hours")
        if namespace and name and age is not None:
            parts.append(f"{namespace}/{name}={_format_float(age)}h")
    return "jobs_active_oldest: " + "; ".join(parts) if parts else ""


def _append_postgres(lines: list[str], summary: dict[str, Any]) -> None:
    postgres = summary.get("postgres") if isinstance(summary.get("postgres"), dict) else {}
    if not postgres:
        return
    hottest = postgres.get("hottest_db") or ""
    lines.append(
        "postgres: used={used}, max={max}, hottest_db={hottest}".format(
            used=postgres.get("used"),
            max=postgres.get("max"),
            hottest=hottest,
        )
    )
    used = postgres.get("used")
    max_conn = postgres.get("max")
    if used is not None or max_conn is not None:
        lines.append(f"postgres_connections_total: used={_format_float(used)}, max={_format_float(max_conn)}")
    by_db = postgres.get("by_db")
    if isinstance(by_db, list) and by_db:
        parts = []
        for entry in by_db:
            metric = entry.get("metric") if isinstance(entry, dict) else {}
            value = entry.get("value")
            if isinstance(value, list) and len(value) >= _VALUE_PAIR_LEN:
                value = value[1]
            name = metric.get("datname") if isinstance(metric, dict) else None
            if name and value is not None:
                parts.append(f"{name}={_format_float(value)}")
        if parts:
            lines.append("postgres_connections_by_db: " + "; ".join(parts))


def _append_hottest(lines: list[str], summary: dict[str, Any]) -> None:
    hottest = summary.get("hottest") if isinstance(summary.get("hottest"), dict) else {}
    if not hottest:
        return
    hardware_map = summary.get("hardware_by_node")
    if not isinstance(hardware_map, dict):
        hardware_map = {}
    parts = []
    for key, entry in hottest.items():
        if not isinstance(entry, dict):
            continue
        node = entry.get("node")
        hardware = hardware_map.get(node) if node else None
        if key in {"net", "io"}:
            value = _format_rate_bytes(entry.get("value"))
        else:
            value = _format_float(entry.get("value"))
            if value and key in {"cpu", "ram", "disk"}:
                value = f"{value}%"
        if node:
            label = node
            if hardware:
                label = f"{label} [{hardware}]"
            parts.append(f"{key}={label} ({value})")
    if parts:
        lines.append("hottest: " + "; ".join(parts))


def _append_workloads(lines: list[str], summary: dict[str, Any]) -> None:
    workloads = summary.get("workloads")
    if not isinstance(workloads, list) or not workloads:
        return
    lines.append(f"workloads: total={len(workloads)}")
    top_workloads = sorted(
        (item for item in workloads if isinstance(item, dict)),
        key=lambda item: (-int(item.get("pods_total") or 0), item.get("workload") or ""),
    )[:5]
    if not top_workloads:
        return
    parts = []
    for item in top_workloads:
        namespace = item.get("namespace")
        name = item.get("workload")
        pods_total = item.get("pods_total")
        primary = item.get("primary_node")
        if namespace and name:
            label = f"{namespace}/{name}={pods_total}"
            if primary:
                label = f"{label} (primary={primary})"
            parts.append(label)
    if parts:
        lines.append("workloads_top: " + "; ".join(parts))


def _append_topology(lines: list[str], summary: dict[str, Any]) -> None:  # noqa: C901
    topology = summary.get("topology") if isinstance(summary.get("topology"), dict) else {}
    if not topology:
        return
    nodes = topology.get("nodes") if isinstance(topology.get("nodes"), list) else []
    workloads = topology.get("workloads") if isinstance(topology.get("workloads"), list) else []
    if nodes:
        parts = []
        for entry in nodes[:5]:
            if not isinstance(entry, dict):
                continue
            node = entry.get("node")
            top = entry.get("workloads_top") if isinstance(entry.get("workloads_top"), list) else []
            if not node or not top:
                continue
            items = ", ".join([f"{name}({count})" for name, count in top if name and count is not None])
            if items:
                parts.append(f"{node}={items}")
        if parts:
            lines.append("node_workloads_top: " + "; ".join(parts))
    if workloads:
        parts = []
        for entry in workloads[:5]:
            if not isinstance(entry, dict):
                continue
            namespace = entry.get("namespace")
            name = entry.get("workload")
            nodes_top = entry.get("nodes_top") if isinstance(entry.get("nodes_top"), list) else []
            if not namespace or not name:
                continue
            nodes_label = ", ".join([f"{node}:{count}" for node, count in nodes_top if node])
            label = f"{namespace}/{name}"
            if nodes_label:
                label = f"{label} [{nodes_label}]"
            parts.append(label)
        if parts:
            lines.append("workload_nodes_top: " + "; ".join(parts))


def _append_flux(lines: list[str], summary: dict[str, Any]) -> None:
    flux = summary.get("flux") if isinstance(summary.get("flux"), dict) else {}
    if not flux:
        return
    not_ready = flux.get("not_ready")
    if not_ready is not None:
        lines.append(f"flux_not_ready: {not_ready}")
    items = flux.get("items")
    if isinstance(items, list) and items:
        parts = []
        for item in items[:10]:
            if not isinstance(item, dict):
                continue
            name = item.get("name") or ""
            namespace = item.get("namespace") or ""
            reason = item.get("reason") or ""
            suspended = item.get("suspended")
            label = f"{namespace}/{name}".strip("/")
            if reason:
                label = f"{label} ({reason})"
            if suspended:
                label = f"{label} [suspended]"
            if label:
                parts.append(label)
        if parts:
            lines.append("flux_not_ready_items: " + "; ".join(parts))


__all__ = [name for name in globals() if not name.startswith("__")]
