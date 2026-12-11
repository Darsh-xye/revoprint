"""Minimal Prometheus-format counters, no extra dependency."""
from __future__ import annotations

import threading
from collections import Counter


class Metrics:
    def __init__(self):
        self.lock = threading.Lock()
        self.requests = Counter()           # (method, route, status) -> n
        self.duration_sum = Counter()       # route -> seconds
        self.duration_count = Counter()
        self.decisions = Counter()          # (kind, result) -> n

    def observe(self, method: str, route: str, status: int, seconds: float):
        with self.lock:
            self.requests[(method, route, status)] += 1
            self.duration_sum[route] += seconds
            self.duration_count[route] += 1

    def decision(self, kind: str, accepted: bool):
        with self.lock:
            self.decisions[(kind, "accept" if accepted else "reject")] += 1

    def render(self) -> str:
        out = ["# TYPE revoprint_requests_total counter"]
        with self.lock:
            for (m, r, s), n in sorted(self.requests.items()):
                out.append(f'revoprint_requests_total{{method="{m}",route="{r}",status="{s}"}} {n}')
            out.append("# TYPE revoprint_request_seconds summary")
            for r in sorted(self.duration_count):
                out.append(f'revoprint_request_seconds_sum{{route="{r}"}} {self.duration_sum[r]:.6f}')
                out.append(f'revoprint_request_seconds_count{{route="{r}"}} {self.duration_count[r]}')
            out.append("# TYPE revoprint_decisions_total counter")
            for (k, res), n in sorted(self.decisions.items()):
                out.append(f'revoprint_decisions_total{{kind="{k}",result="{res}"}} {n}')
        return "\n".join(out) + "\n"
