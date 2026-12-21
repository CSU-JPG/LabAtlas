"""HTTP only exposes the agent contract; never exposes verification or process control."""
import json
import select
import socket
import struct
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import BoundedSemaphore

from .camera_wire import ACTION_SEQUENCE_FORMAT, SEQUENCE_FORMAT, SNAPSHOT_FORMAT, encode_snapshot
from ..client import OBSERVATION_FORMAT
from .core import RequestError
from .json_codec import reject_constant, unique_pairs


MAX_BODY = 65_536


class RobotServer(ThreadingHTTPServer):
    def __init__(self, address, trial, *, reset_request_timeout=None):
        self.trial = trial
        self.reset_request_timeout = reset_request_timeout
        self.slots = BoundedSemaphore(16)
        super().__init__(address, Handler)
        self.timeout = 0.2

    def process_request(self, request, address):
        if not self.slots.acquire(blocking=False):
            self.shutdown_request(request)
            return
        try:
            super().process_request(request, address)
        except BaseException:
            self.slots.release()
            raise

    def process_request_thread(self, request, address):
        try:
            super().process_request_thread(request, address)
        finally:
            self.slots.release()

    def get_request(self):
        sock, addr = super().get_request()
        sock.settimeout(10)
        return sock, addr


class Handler(BaseHTTPRequestHandler):
    server_version = "LabAtlas"
    sys_version = ""

    def log_message(self, *_args):
        pass

    def send_error(self, code, message=None, explain=None):
        self._json(code, {"error": "Unsupported or malformed HTTP request"})

    def _respond(self, status, body, content_type):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, status, response):
        self._respond(status, json.dumps(response, separators=(",", ":"), allow_nan=False).encode(), "application/json")

    def _body(self):
        if self.headers.get("Transfer-Encoding") is not None:
            raise RequestError("Transfer encoding not supported")
        lengths = self.headers.get_all("Content-Length") or []
        if len(lengths) != 1 or not lengths[0].isascii() or not lengths[0].isdigit() or len(lengths[0]) > 8:
            raise RequestError("A valid Content-Length is required")
        size = int(lengths[0])
        if not 0 < size <= MAX_BODY:
            raise RequestError("Body exceeds limit or is empty", 413)
        if self.headers.get_content_type() != "application/json":
            raise RequestError("Expected application/json", 415)
        try:
            raw = self.rfile.read(size)
            if len(raw) != size:
                raise ValueError("Incomplete body")
            return json.loads(raw.decode("utf-8"), parse_constant=reject_constant, object_pairs_hook=unique_pairs)
        except (UnicodeError, ValueError, RecursionError, OSError):
            raise RequestError("Malformed JSON body") from None

    def _peer_closed(self):
        try:
            readable, _, _ = select.select([self.connection], [], [], 0)
            return bool(readable) and self.connection.recv(1, socket.MSG_PEEK) == b""
        except (OSError, ValueError):
            return True

    def _dispatch(self, method):
        trial = self.server.trial
        route = self.path
        if method == "GET":
            if route == "/spec":
                spec = {**trial.spec, "budget": asdict(trial.budget)}
                if self.server.reset_request_timeout is not None:
                    spec["reset_request_timeout_s"] = self.server.reset_request_timeout
                spec["background_reset"] = True
                return self._json(200, spec)
            if route == "/status":
                return self._json(200, trial.status_snapshot())
        if method == "POST":
            if route == "/observe":
                body = self._body()
                if isinstance(body, dict) and ("video_fps" in body or body.get("seconds", 0) != 0):
                    sequence = trial.observe_sequence(body, disconnected=self._peer_closed)
                    return self._respond(200, sequence, SEQUENCE_FORMAT)
                if isinstance(body, dict) and {"cameras", "depth", "seconds"} & body.keys():
                    obs, frames = trial.observe_snapshot(body, disconnected=self._peer_closed)
                    return self._respond(200, encode_snapshot(obs, frames), SNAPSHOT_FORMAT)
                obs, image = trial.observe(body, disconnected=self._peer_closed)
                if image is None:
                    return self._json(200, obs)
                header = json.dumps({"camera": body["camera"], "bytes": len(image), "observation": obs},
                                    separators=(",", ":"), allow_nan=False).encode()
                return self._respond(200, struct.pack(">I", len(header)) + header + image, OBSERVATION_FORMAT)
            if route == "/inspect-camera":
                obs, frames = trial.inspect_camera(self._body(), disconnected=self._peer_closed)
                return self._respond(200, encode_snapshot(obs, frames), SNAPSHOT_FORMAT)
            if route == "/submit":
                result = trial.submit(self._body(), disconnected=self._peer_closed)
                if isinstance(result, bytes):
                    return self._respond(200, result, ACTION_SEQUENCE_FORMAT)
                return self._json(200, result)
            if route == "/kinematics":
                return self._json(200, trial.kinematics(self._body()))
            if route == "/reset":
                payload = self._body()
                if isinstance(payload, dict) and set(payload) == {"wait"} and payload["wait"] is False:
                    return self._json(202, trial.request_reset(disconnected=self._peer_closed))
                return self._json(200, trial.reset(payload, disconnected=self._peer_closed))
        raise RequestError("Unknown route", 404)

    def _send(self, method):
        try:
            try:
                self._dispatch(method)
            except RequestError as exc:
                self._json(exc.status, {"error": str(exc)})
        except (ConnectionError, TimeoutError):
            pass

    def do_GET(self):
        self._send("GET")

    def do_POST(self):
        self._send("POST")
