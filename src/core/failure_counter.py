"""A count of how often some bookkeeping failed in this process, exported to Prometheus where
prometheus_client is installed, and readable directly (``count``) by tests and health checks."""


class FailureCounter:
    def __init__(self, name: str, documentation: str) -> None:
        self.count = 0
        try:
            from prometheus_client import Counter
            self._metric = Counter(name, documentation)
        except Exception:
            self._metric = None

    def inc(self) -> None:
        self.count += 1
        if self._metric is not None:
            self._metric.inc()
