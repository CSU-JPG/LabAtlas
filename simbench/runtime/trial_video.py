"""Bounded trusted MP4 production from actual simulator PNG frames."""
import logging
import os
from pathlib import Path
import select
import shutil
import subprocess
import time

from . import cameras

FPS = 24
RESOLUTION = (1280, 960)
MAX_BYTES = 256 * 1024**2
WRITE_TIMEOUT = 2.
CLOSE_TIMEOUT = 20.


def find_encoder():
    if binary := shutil.which("ffmpeg"):
        return binary
    try:
        import imageio_ffmpeg
        binary = imageio_ffmpeg.get_ffmpeg_exe()
        return binary if Path(binary).is_file() else None
    except (ImportError, OSError, RuntimeError):
        return None


class TrialVideo:
    def __init__(self, directory, binary=None, *, max_frames):
        self.max_frames = max_frames
        path = os.environ.get("LABATLAS_EPISODE_VIDEO")
        self.final = Path(path) if path else directory / "episode-0.mp4"
        self.partial = self.final.with_name("." + self.final.stem + ".part.mp4")
        self.encoder = binary or find_encoder()
        self.process = None
        self.frames = 0
        self.products = {}
        self.state = "ready" if self.encoder else "encoder_missing"
        self.result = None

    @property
    def can_capture(self):
        return self.state == "ready" and self.frames < self.max_frames

    def _terminate(self):
        process, self.process = self.process, None
        if process is not None:
            if process.stdin is not None:
                try:
                    process.stdin.close()
                except OSError:
                    pass
            if process.poll() is None:
                process.kill()
                try:
                    process.wait(timeout=2.)
                except subprocess.TimeoutExpired:
                    pass

    def fail(self, state):
        self.state = state
        try:
            self._terminate()
        except OSError:
            pass
        try:
            self.partial.unlink(missing_ok=True)
        except OSError:
            pass

    def capture_camera(self, session, camera, *, render_step):
        if not self.can_capture:
            return
        try:
            png = cameras.capture_recording(
                session, camera, self.products, resolution=RESOLUTION, render_step=render_step,
            )
        except cameras.RenderChangedPhysics:
            raise
        except (OSError, RuntimeError, ValueError) as exc:
            logging.getLogger(__name__).warning("Trial recording stopped for %s: %s", camera, exc)
            self.fail("capture_error")
        else:
            self.capture(png)

    def close_camera(self):
        cameras.close_products(self.products)

    def capture(self, png):
        if not self.can_capture:
            return
        # Bounded trusted payload. No artifact is emitted for invalid frames.
        if (not isinstance(png, bytes) or len(png) > 4 * 1024**2
                or not png.startswith(b"\x89PNG\r\n\x1a\n")):
            self.fail("bad_render_frame")
            return
        try:
            if self.process is None:
                self.process = subprocess.Popen([
                    self.encoder, "-nostdin", "-hide_banner", "-loglevel", "error", "-n",
                    "-f", "image2pipe", "-framerate", str(FPS), "-c:v", "png", "-i", "pipe:0",
                    "-an", "-c:v", "libx264", "-threads", "2", "-preset", "ultrafast",
                    "-crf", "24", "-maxrate", "2500k", "-bufsize", "5000k",
                    "-pix_fmt", "yuv420p", "-fs", str(MAX_BYTES),
                    # Reserve the index before writing frames to avoid a second file pass at close.
                    "-moov_size", str(4096 + 32 * self.max_frames), str(self.partial),
                ], stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                   bufsize=0)
                os.set_blocking(self.process.stdin.fileno(), False)
            deadline = time.monotonic() + WRITE_TIMEOUT
            payload = memoryview(png)
            fd = self.process.stdin.fileno()
            while payload:
                remaining = deadline - time.monotonic()
                if remaining <= 0 or not select.select([], [fd], [], remaining)[1]:
                    self.fail("encoder_input_timeout")
                    return
                try:
                    count = os.write(fd, payload)
                except BlockingIOError:
                    continue
                if count <= 0:
                    raise OSError("Encoder stopped consuming input")
                payload = payload[count:]
            self.frames += 1
        except (OSError, ValueError, subprocess.SubprocessError):
            self.fail("encoder_input_error")

    def finish(self, *, expected_frames=None):
        """Publish only a complete, verified nonempty encoder output."""
        if self.result is not None:
            return self.result
        if self.state == "ready" and self.process is not None:
            try:
                self.process.stdin.close()
                if self.process.wait(timeout=CLOSE_TIMEOUT):
                    self.fail("encoder_exit_error")
                elif not self.partial.is_file() or not 0 < self.partial.stat().st_size < MAX_BYTES:
                    self.fail("invalid_or_oversized_video")
                else:
                    os.link(self.partial, self.final)
                    self.partial.unlink()
                    self.process = None
                    self.state = (
                        "truncated" if expected_frames is not None and self.frames < expected_frames else "saved"
                    )
            except subprocess.TimeoutExpired:
                self.fail("encoder_close_timeout")
            except (OSError, ValueError, subprocess.SubprocessError):
                self.fail("encoder_export_error")
        elif self.state == "ready":
            self.state = "no_rendered_frames"
        self.result = {"status": self.state, "frames": self.frames, "fps": FPS, "source": "live"}
        if expected_frames is not None:
            self.result["expected_frames"] = expected_frames
        if self.state in ("saved", "truncated"):
            self.result["artifact"] = self.final.name
        return self.result
