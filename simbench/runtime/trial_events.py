"""Append the trusted trial timeline as events occur."""
import json
import logging
from threading import RLock
from time import monotonic, time


FILENAME = "evaluation_events.jsonl"


class TrialEvents:
    def __init__(self, path):
        self.lock = RLock()
        self.offset = time() - monotonic()
        self.stream = None
        if path is not None:
            try:
                self.stream = path.open("x", encoding="utf-8", buffering=1)
            except OSError:
                logging.getLogger(__name__).exception("Could not open the trial event log")

    def record(self, event, *, at, **details):
        with self.lock:
            if self.stream is None:
                return
            row = {"event": event, "monotonic_s": at, "wall_time_unix_s": at + self.offset, **details}
            try:
                self.stream.write(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")
            except OSError:
                logging.getLogger(__name__).exception("Could not write the trial event log")
                self.close()

    def close(self):
        with self.lock:
            stream, self.stream = self.stream, None
            if stream is not None:
                try:
                    stream.close()
                except OSError:
                    logging.getLogger(__name__).exception("Could not close the trial event log")
