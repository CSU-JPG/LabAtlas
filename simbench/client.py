"""Standard-library client; image bytes stay in the Python process by default."""
import json
import os
import struct
from time import monotonic, sleep
from urllib.error import HTTPError
from urllib.request import ProxyHandler, Request, build_opener, urlopen

from .runtime.camera_wire import (
    ACTION_SEQUENCE_FORMAT, MAX_SEQUENCE, MAX_SNAPSHOT, SEQUENCE_FORMAT, SNAPSHOT_FORMAT,
    decode_action_sequence, decode_sequence, decode_snapshot,
)


OBSERVATION_FORMAT = "application/x-labatlas-observation"
_UNSET = object()


class RobotClient:
    def __init__(self, base_url=None, timeout=None, use_proxy=True):
        self.base_url = (base_url or os.environ.get("LABATLAS_API_URL", "http://127.0.0.1:8080")).rstrip("/")
        self.timeout = 200 if timeout is None else timeout
        self.reset_timeout = timeout
        self._open = urlopen if use_proxy else build_opener(ProxyHandler({})).open

    def _request(self, route, payload=None, *, timeout=None):
        body = None if payload is None else json.dumps(payload, allow_nan=False).encode()
        req = Request(self.base_url + route, data=body, headers={
            "Content-Type": "application/json",
            "Accept": ", ".join(("application/json", OBSERVATION_FORMAT, SNAPSHOT_FORMAT, SEQUENCE_FORMAT, ACTION_SEQUENCE_FORMAT)),
        })
        try:
            with self._open(req, timeout=self.timeout if timeout is None else timeout) as response:
                content_type = response.headers.get_content_type()
                limit = MAX_SEQUENCE if content_type in (SEQUENCE_FORMAT, ACTION_SEQUENCE_FORMAT) else MAX_SNAPSHOT
                result = response.read(limit + 1)
        except HTTPError as exc:
            try:
                error = json.loads(exc.read(4096))["error"]
            except (KeyError, ValueError, TypeError):
                error = "Request failed"
            raise RuntimeError(f"Robot API HTTP {exc.code}: {error}") from None
        if len(result) > limit:
            raise ValueError("Response exceeds size limit")
        if content_type == ACTION_SEQUENCE_FORMAT:
            return decode_action_sequence(result)
        if content_type == SEQUENCE_FORMAT:
            return decode_sequence(result)
        if content_type == SNAPSHOT_FORMAT:
            return decode_snapshot(result)
        if content_type == OBSERVATION_FORMAT:
            if len(result) < 4:
                raise ValueError("Missing observation header")
            size = struct.unpack(">I", result[:4])[0]
            if not 0 < size <= len(result) - 4:
                raise ValueError("Invalid observation header")
            frame = json.loads(result[4:4 + size])
            png = result[4 + size:]
            if len(png) != frame["bytes"] or not png.startswith(b"\x89PNG\r\n\x1a\n"):
                raise ValueError("Invalid observation PNG body")
            frame["observation"]["camera"] = {frame["camera"]: {"mime_type": "image/png", "data": png}}
            return frame["observation"]
        return json.loads(result)

    def spec(self):
        return self._request("/spec")

    def status(self):
        return self._request("/status")

    def observe(self, camera=None, *, cameras=_UNSET, depth="none", seconds=0, video_fps=None):
        if cameras is _UNSET and depth == "none" and seconds == 0 and video_fps is None:
            return self._request("/observe", {} if camera is None else {"camera": camera})
        if camera is not None:
            raise ValueError("Use either legacy camera or calibrated cameras")
        request = {"depth": depth, "seconds": seconds}
        if cameras is not _UNSET:
            request["cameras"] = cameras
        if video_fps is not None:
            request["video_fps"] = video_fps
        return self._request("/observe", request)

    def inspect_camera(self, *, azimuth_deg, elevation_deg, distance_m):
        """Take one calibrated RGB snapshot with the free camera."""
        return self._request("/inspect-camera", {"azimuth_deg": azimuth_deg,
                                                "elevation_deg": elevation_deg, "distance_m": distance_m})

    def fk(self, side, q):
        return self._request("/kinematics", {"op": "fk", "side": side, "q": list(q)})

    def ik(self, side, pose, *, seed=None):
        request = {"op": "ik", "side": side, "pose": pose}
        if seed is not None:
            request["seed"] = list(seed)
        return self._request("/kinematics", request)

    def submit(self, actions, *, cameras=_UNSET, video_fps=None, depth="none"):
        payload = {"actions": actions}
        if cameras is not _UNSET:
            payload["cameras"] = cameras
        if video_fps is not None:
            payload["video_fps"] = video_fps
        if depth != "none":
            payload["depth"] = depth
        return self._request("/submit", payload)

    def reset(self, *, timeout=None, wait=True):
        """Restart the episode. With wait=False, use status() to check when it is ready."""
        if not wait:
            return self._request("/reset", {"wait": False}, timeout=timeout)
        limit = self.reset_timeout if timeout is None else timeout
        if limit is None:
            spec = self.spec()
            limit = spec.get("reset_request_timeout_s")
            if limit is None:
                limit = self.status()["remaining_time_s"] + 5
            if spec.get("background_reset"):
                accepted = self.reset(wait=False)
                deadline = monotonic() + limit
                state = accepted
                while state["reset_in_progress"]:
                    remaining = deadline - monotonic()
                    if remaining <= 0:
                        raise TimeoutError("Simulator reset is still in progress")
                    sleep(min(.5, remaining))
                    state = self.status()
                if state["remaining_resets"] != accepted["remaining_resets"] - 1:
                    raise RuntimeError("Simulator reset did not complete")
                return state
        return self._request("/reset", {}, timeout=limit)
