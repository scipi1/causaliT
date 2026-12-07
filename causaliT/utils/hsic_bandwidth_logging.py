"""Scoped observation of computed residual bandwidths, without retaining graphs."""

from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps
from inspect import signature


_observer = ContextVar("hsic_bandwidth_observer", default=None)


@contextmanager
def observe_residual_bandwidths(callback):
    """Call callback(context, variable_index, detached_sigma) for each computation."""
    token = _observer.set(callback)
    try:
        yield
    finally:
        _observer.reset(token)


def report_residual_bandwidth(sigma, index, context):
    """Report an actual computed bandwidth, returning it unchanged."""
    callback = _observer.get()
    if callback is not None:
        callback(context, index, sigma.detach())
    return sigma


def log_residual_bandwidths(method):
    """Send computed bandwidths to the forecaster loggers, batched per call.

    All events of one wrapped call are collected and logged in a SINGLE
    ``logger.log_metrics`` call with STABLE metric names (one column per
    ``(stage, method, context, variable)``).  The same residual sigma is
    typically recomputed once per source pair; duplicates are averaged so the
    logged value stays exact for the common case.  Per-event logging would
    make Lightning's CSV logger append one row per event and rewrite the
    header whenever a new ``call_N`` key appears.

    Nested instrumented methods use their own context. No logger means no
    overhead beyond the observer check at each bandwidth computation.
    """
    sig = signature(method)

    @wraps(method)
    def wrapped(self, *args, **kwargs):
        trainer = getattr(self, "_trainer", None)
        loggers = getattr(trainer, "loggers", None)
        if not loggers or not getattr(trainer, "is_global_zero", True):
            return method(self, *args, **kwargs)
        # Logged straight to the loggers (not via self.log): apply the
        # training.log_level gate here (research-level diagnostics).
        wants = getattr(self, "wants", None)
        if callable(wants) and not wants("train/hsic_sigma_res/x"):
            return method(self, *args, **kwargs)
        bound = sig.bind(self, *args, **kwargs)
        stage = bound.arguments.get("stage", "train" if self.training else "val")
        events = {}

        def emit(context, index, sigma):
            key = (context, index)
            total, count = events.get(key, (0.0, 0))
            events[key] = (total + sigma.item(), count + 1)

        try:
            with observe_residual_bandwidths(emit):
                result = method(self, *args, **kwargs)
        finally:
            if events:
                prefix = f"{stage}/hsic_sigma_res/{method.__name__.strip('_')}"
                metric = {f"{prefix}/{ctx}/var_{idx}": total / count
                          for (ctx, idx), (total, count) in events.items()}
                for metric_logger in loggers:
                    metric_logger.log_metrics(metric, step=trainer.global_step)
        return result

    return wrapped