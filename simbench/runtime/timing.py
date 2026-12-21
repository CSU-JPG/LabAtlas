"""Measure trusted rendering separately from the trial's wall deadline."""
from bisect import bisect_right
from contextlib import contextmanager
from contextvars import ContextVar
import json
from math import isfinite
import os
import stat
from threading import Lock
from time import monotonic, time


render_reporter = ContextVar("render_reporter", default=None)


@contextmanager
def render_phase():
    report = render_reporter.get()
    if report is None:
        yield
        return
    # Camera captures may call the same measurement wrapper on the renderer itself.
    token = render_reporter.set(None)
    try:
        with report():
            yield
    finally:
        render_reporter.reset(token)


class InferenceIntervals:
    """Union of concurrent model requests, on the simulator's monotonic clock."""

    def __init__(self):
        self.stream = None
        self.active = set()
        self.start = None
        self.intervals = []
        self.last_event = 0.
        self.seen = False
        self.complete = False
        self.failed = False

    def record(self, call, stamp, started):
        if type(stamp) not in (int, float) or not isfinite(stamp) or stamp < 0:
            raise ValueError("Invalid model request timestamp")
        if not started and call not in self.active:
            return
        stamp = self.last_event = max(self.last_event, stamp)
        if started:
            self.seen = True
            if not self.active:
                self.start = stamp
            self.active.add(call)
        else:
            self.active.remove(call)
            if not self.active:
                self.intervals.append((self.start, stamp))
                self.start = None

    def close(self):
        if self.stream is not None:
            self.stream.close()

    def state(self):
        if self.failed:
            return "failed"
        if not self.seen:
            return "pending"
        return "complete" if self.complete and not self.active else "live"


class InferenceTrace(InferenceIntervals):
    """Follow only request timing from the pinned Codex rollout trace."""

    def __init__(self, root, offset=None):
        super().__init__()
        self.root = root
        self.offset = time() - monotonic() if offset is None else offset
        self.next_read = 0.

    def refresh(self, now, *, force=False):
        if self.complete or self.failed or (not force and now < self.next_read):
            return
        self.next_read = now + .1
        try:
            if self.stream is None:
                paths = list(self.root.glob("*/trace.jsonl"))
                if not paths:
                    return
                if len(paths) != 1:
                    raise ValueError("Expected one Codex trace")
                self.stream = paths[0].open("rb")
            if not os.path.exists(self.stream.name) or os.fstat(self.stream.fileno()).st_size < self.stream.tell():
                raise ValueError("Codex rollout trace was removed or truncated")
            while line := self.stream.readline():
                if not line.endswith(b"\n"):
                    self.stream.seek(-len(line), 1)
                    break
                event = json.loads(line)
                if event["schema_version"] != 3:
                    raise ValueError("Unsupported Codex rollout trace schema")
                if event["payload"]["type"] == "recording_completed":
                    self.complete = True
                    break
                self._event(event)
        except (OSError, KeyError, TypeError, ValueError):
            self.failed = True

    def _event(self, event):
        payload = event["payload"]
        kind = payload["type"]
        if kind in {"inference_started", "inference_completed", "inference_failed", "inference_cancelled"}:
            call = payload["inference_call_id"]
        elif kind in {"compaction_request_started", "compaction_request_completed", "compaction_request_failed"}:
            call = payload["compaction_request_id"]
        else:
            return
        self.record(call, event["wall_time_unix_ms"] / 1000 - self.offset, kind.endswith("_started"))


class InferenceSignals(InferenceIntervals):
    """Read trusted Codex hook notifications from a separate named pipe."""

    def __init__(self, path, *, emit=None):
        super().__init__()
        self.path = path
        self.emit = emit
        self.pending = b""

    def refresh(self):
        if self.failed:
            return
        try:
            if self.stream is None:
                try:
                    fd = os.open(self.path, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW)
                except FileNotFoundError:
                    return
                self.stream = os.fdopen(fd, "rb", buffering=0)
                if not stat.S_ISFIFO(os.fstat(fd).st_mode):
                    raise ValueError("Model request signal must be a FIFO")
            while block := self.stream.read(4096):
                *rows, self.pending = (self.pending + block).split(b"\n")
                for row in rows:
                    stamp, kind, *call = json.loads(row)
                    if kind == "ready" and not call:
                        self.seen = True
                    elif kind in ("start", "end") and len(call) in (2, 3):
                        request_id, attempt = call[:2]
                        self.record((request_id, attempt), stamp, kind == "start")
                        if self.emit is not None:
                            self.emit("model_request_" + kind, at=stamp, request_id=request_id,
                                      attempt=attempt, details=call[2] if len(call) == 3 else {})
                    else:
                        raise ValueError("Invalid model request signal")
                if len(self.pending) > 512:
                    raise ValueError("Invalid partial model request signal")
        except (OSError, TypeError, ValueError):
            self.failed = True


class RenderMeter:
    """Credit only rendering outside the union of active model requests."""

    def __init__(self, clock=monotonic, *, inference=None, signals=None, emit=None):
        self.clock = clock
        self.inference = inference
        self.signals = signals
        self.emit = emit
        self.lock = Lock()
        self.starts, self.ends, self.totals = [], [], []
        self.accounting_start = 0.
        self.active_since = None
        self.overlap_key = None
        self.overlap = 0.

    def start_clock(self):
        with self.lock:
            # A late inference source must never credit pre-Agent camera warm-up.
            self.accounting_start = self.clock()
            self.starts.clear()
            self.ends.clear()
            self.totals.clear()
            self.overlap_key = None
            if self.active_since is not None:
                self.active_since = max(self.active_since, self.accounting_start)
            return self.accounting_start

    def begin(self, timestamp):
        with self.lock:
            self.active_since = max(timestamp, self.accounting_start)

    def end(self, timestamp=None):
        with self.lock:
            start, self.active_since = self.active_since, None
            if start is not None:
                end = self.clock() if timestamp is None else timestamp
                if end > start:
                    self.starts.append(start)
                    self.ends.append(end)
                    previous = self.totals[-1] if self.totals else 0.
                    self.totals.append(previous + (end - start))
                    if self.emit is not None:
                        self.emit("render", at=end, started_monotonic_s=start)

    def _rendered_before(self, timestamp):
        i = bisect_right(self.ends, timestamp)
        total = self.totals[i - 1] if i else 0.
        start = self.starts[i] if i < len(self.starts) else self.active_since
        return total + (max(0., timestamp - start) if start is not None else 0.)

    def snapshot(self, cutoff=None):
        with self.lock:
            now = self.clock()
            until = now if cutoff is None else cutoff
            rendered = self._rendered_before(until)
            trace = self.inference
            if trace is None:
                return until, rendered, rendered
            trace.refresh(now, force=cutoff is not None)
            if self.signals is not None:
                self.signals.refresh()
            source = self._inference_source()
            if source is None:
                return until, 0., rendered
            trace = source
            closed = trace.intervals
            if cutoff is not None:
                overlap = sum(self._rendered_before(min(until, end)) - self._rendered_before(start)
                              for start, end in closed if start < until)
            else:
                key = trace, len(closed), self._rendered_before(closed[-1][1]) if closed else 0.
                if self.overlap_key != key:
                    self.overlap = sum(self._rendered_before(end) - self._rendered_before(start)
                                       for start, end in closed)
                    self.overlap_key = key
                overlap = self.overlap
            if trace.start is not None and trace.start < until:
                overlap += rendered - self._rendered_before(trace.start)
            return until, max(0., rendered - overlap), rendered

    def _inference_source(self):
        trace, signals = self.inference, self.signals
        trace_usable = trace.seen and not trace.failed
        if signals is not None and signals.seen and not signals.failed:
            if not trace_usable:
                return signals
            # A missing post-request hook can leave the FIFO interval open after the rollout is idle.
            rollout_closed_after_hook_start = (signals.start is not None and bool(trace.intervals)
                                               and trace.intervals[-1][1] > signals.start)
            if signals.last_event > trace.last_event and not rollout_closed_after_hook_start:
                return signals
        return trace if trace_usable else None

    def inference_state(self):
        if self.inference is None:
            return "disabled"
        if self.signals is not None and self._inference_source() is self.signals:
            return "request_signals"
        return self.inference.state()

    def charged_now(self):
        now, credited, _ = self.snapshot()
        return now - credited
