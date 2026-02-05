from __future__ import annotations

from dataclasses import dataclass
import re


@dataclass(frozen=True)
class IntentMatch:
    kind: str
    score: int


_COUNT_TERMS = r"(how\\s+many|count|number\\s+of|total|totals|tally|amount\\s+of|quantity|sum\\s+of|overall|in\\s+total|all\\s+up)"
_NODE_TERMS = r"(nodes?|workers?|worker\\s+nodes?|cluster\\s+nodes?|machines?|hosts?|members?|instances?|servers?|agents?|control[-\\s]?plane|control\\s+plane)"
_READY_TERMS = r"(ready|unready|not\\s+ready|down|offline|not\\s+responding|missing|lost|gone|drain(?:ed|ing)?|cordon(?:ed|ing)?)"
_HOTTEST_TERMS = r"(hottest|hot|highest|max(?:imum)?|peak|top|most|worst|spikiest|heaviest|largest|biggest|noisiest|loudest)"
_CPU_TERMS = r"(cpu|processor|processors|compute|core|cores|load|load\\s+avg|load\\s+average|util(?:ization)?|usage)"
_RAM_TERMS = r"(ram|memory|mem|heap|rss|resident|swap)"
_NET_TERMS = r"(net|network|bandwidth|throughput|traffic|rx|tx|ingress|egress|bits|bytes|packets|pps|bps)"
_IO_TERMS = r"(io|i/o|disk\\s+io|disk\\s+activity|read/?write|storage\\s+io|iops|latency)"
_DISK_TERMS = r"(disk|storage|volume|pvc|filesystem|fs|capacity|space|full|usage)"
_PG_TERMS = r"(postgres|postgresql|pg\\b|database|db|sql|psql)"
_CONN_TERMS = r"(connections?|conn|pool|sessions?|clients?|active\\s+connections?|open\\s+connections?)"
_DB_HOT_TERMS = r"(hottest|busiest|most|largest|top|heaviest|noisiest|highest\\s+load)"
_NAMESPACE_TERMS = r"(namespace|namespaces|ns\\b|tenant|workload\\s+namespace)"
_PODS_TERMS = r"(pods?|workloads?|tasks?|containers?|deployments?|jobs?|cronjobs?|daemonsets?|statefulsets?)"
_NON_RPI_TERMS = r"(non[-\\s]?raspberry|not\\s+raspberry|non[-\\s]?rpi|not\\s+rpi|amd64|x86|x86_64|intel|ryzen|jetson|arm64\\b(?!.*rpi))"
_PRESSURE_TERMS = r"(pressure|overload|hotspot|bottleneck|saturation|headroom|strain|stress|critical|warning|at\\s+capacity|near\\s+limit)"


def route_intent(question: str) -> IntentMatch | None:
    text = (question or "").lower()
    if not text:
        return None

    if re.search(_COUNT_TERMS, text) and (re.search(_NODE_TERMS, text) or "cluster" in text):
        return IntentMatch("nodes_count", 90)
    if re.search(_READY_TERMS, text) and (re.search(_NODE_TERMS, text) or "cluster" in text or "workers" in text):
        return IntentMatch("nodes_ready", 85)
    if re.search(_NON_RPI_TERMS, text) and (re.search(_NODE_TERMS, text) or "cluster" in text):
        return IntentMatch("nodes_non_rpi", 80)

    if re.search(_HOTTEST_TERMS, text) and re.search(_CPU_TERMS, text):
        return IntentMatch("hottest_cpu", 80)
    if re.search(_HOTTEST_TERMS, text) and re.search(_RAM_TERMS, text):
        return IntentMatch("hottest_ram", 80)
    if re.search(_HOTTEST_TERMS, text) and re.search(_NET_TERMS, text):
        return IntentMatch("hottest_net", 80)
    if re.search(_HOTTEST_TERMS, text) and re.search(_IO_TERMS, text):
        return IntentMatch("hottest_io", 80)
    if re.search(_HOTTEST_TERMS, text) and re.search(_DISK_TERMS, text):
        return IntentMatch("hottest_disk", 80)

    if re.search(_PG_TERMS, text) and re.search(_CONN_TERMS, text):
        return IntentMatch("postgres_connections", 80)
    if re.search(_PG_TERMS, text) and re.search(_DB_HOT_TERMS, text):
        return IntentMatch("postgres_hottest", 75)

    if re.search(_NAMESPACE_TERMS, text) and re.search(_PODS_TERMS, text):
        return IntentMatch("namespace_most_pods", 75)

    if re.search(_PRESSURE_TERMS, text) and re.search(_NODE_TERMS, text):
        return IntentMatch("pressure_summary", 70)

    return None
