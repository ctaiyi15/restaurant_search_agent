
from contextvars import ContextVar
from time import perf_counter


class RunMetrics:
    def __init__(self):
        self.elapsed_seconds = None
        self.llm_calls = 0
        self.missing_usage_calls = 0
        self.input_tokens = 0
        self.output_tokens = 0
        self.total_tokens = 0
        self.cached_input_tokens = 0
        self.reasoning_tokens = 0
        self._started = None
        self._context_token = None

    def start(self):
        self._started = perf_counter()
        self._context_token = _current_metrics.set(self)

    def stop(self):
        if self._context_token is not None:
            self.elapsed_seconds = perf_counter() - self._started
            _current_metrics.reset(self._context_token)
            self._context_token = None

    def record_usage(self, usage):
        if usage is None:
            self.missing_usage_calls += 1
            return
        self.input_tokens += usage.input_tokens
        self.output_tokens += usage.output_tokens
        self.total_tokens += usage.total_tokens
        for field, details, key in (
            ("cached_input_tokens", getattr(usage, "input_tokens_details", None), "cached_tokens"),
            ("reasoning_tokens", getattr(usage, "output_tokens_details", None), "reasoning_tokens"),
        ):
            value = getattr(details, key, None)
            previous = getattr(self, field)
            setattr(self, field, previous + value if previous is not None and value is not None else None)

    def lines(self):
        if self._started is None:
            status = "not_recorded"
        elif self.missing_usage_calls:
            status = "partial"
        else:
            status = "complete" if self.llm_calls else "no_requests"
        elapsed = f"{self.elapsed_seconds:.3f}" if self.elapsed_seconds is not None else "not_available"
        return [
            f"ELAPSED_SECONDS: {elapsed}",
            f"LLM_CALLS: {self.llm_calls}",
            f"TOKEN_USAGE_STATUS: {status}",
            f"LLM_CALLS_WITHOUT_USAGE: {self.missing_usage_calls}",
            f"INPUT_TOKENS: {self.input_tokens}",
            f"CACHED_INPUT_TOKENS: {self.cached_input_tokens if self.cached_input_tokens is not None else 'not_available'}",
            f"OUTPUT_TOKENS: {self.output_tokens}",
            f"REASONING_TOKENS: {self.reasoning_tokens if self.reasoning_tokens is not None else 'not_available'}",
            f"TOTAL_TOKENS: {self.total_tokens}",
        ]

_current_metrics = ContextVar("run_metrics", default=None)

def call_model(request, **kwargs):
    metrics = _current_metrics.get()
    if metrics is not None:
        metrics.llm_calls += 1
    try:
        response = request(**kwargs)
    except BaseException:
        if metrics is not None:
            metrics.missing_usage_calls += 1
        raise
    if metrics is not None:
        metrics.record_usage(getattr(response, "usage", None))
    return response
