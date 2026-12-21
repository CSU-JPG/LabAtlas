"""Send Codex request timing and usage through the private trial pipe."""
import json
import os
import stat
import sys
from time import monotonic
from uuid import UUID


def main():
    if sys.argv[2:] == ["--ready"]:
        signal = [monotonic(), "ready"]
    else:
        event = json.load(sys.stdin)
        kind = {"PreModelRequest": "start", "PostModelRequest": "end"}[event["hook_event_name"]]
        attempt = event["attempt_number"]
        if type(attempt) is not int or not 1 <= attempt <= 2**32 - 1:
            raise ValueError("Invalid model request attempt")
        details = {}
        sampling = event.get("kind")
        if sampling in ("sampling", "foreground_compaction", "background_compaction"):
            details["kind"] = sampling
        if kind == "end":
            status = event.get("status")
            if status in ("completed", "failed", "cancelled"):
                details["status"] = status
            usage = event.get("token_usage")
            if isinstance(usage, dict):
                details["token_usage"] = {
                    key: count for key in ("input_tokens", "cached_input_tokens", "output_tokens",
                                           "reasoning_output_tokens", "total_tokens")
                    if type(count := usage.get(key)) is int and 0 <= count < 2**64
                }
        signal = [monotonic(), kind, str(UUID(event["request_id"])), attempt, details]

    message = (json.dumps(signal, separators=(",", ":")) + "\n").encode()
    flags = os.O_WRONLY | os.O_NOFOLLOW
    # The hook's timeout also bounds waiting for the simulator to read the pipe.
    with os.fdopen(os.open(sys.argv[1], flags), "wb", buffering=0) as stream:
        if not stat.S_ISFIFO(os.fstat(stream.fileno()).st_mode):
            raise ValueError("Model request signal must be a FIFO")
        stream.write(message)


if __name__ == "__main__":
    main()
