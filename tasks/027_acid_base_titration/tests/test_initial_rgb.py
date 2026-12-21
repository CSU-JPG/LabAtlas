"""Regression tests for the titration session's initial RGB capture."""
import base64
import io
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from PIL import Image

TASK = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(TASK / "environment" / "sim"), str(TASK.parents[1])]
from runtime import Session
from simbench.runtime import cameras


def frame(*, blank=False):
    image = Image.new("RGB", (640, 480), "black")
    if not blank:
        image.putpixel((0, 0), (255, 255, 255))
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return {"data_b64": base64.b64encode(buffer.getvalue())}


class InitialRGBTest(unittest.TestCase):
    def test_recreates_render_product_when_first_frames_are_unavailable(self):
        session = SimpleNamespace(products={}, capture=Mock(side_effect=[
            cameras.CameraUnavailable("RGB sensor did not return the declared image dimensions"),
            frame(blank=True),
            frame(),
        ]))
        with patch.object(cameras, "close_products") as close:
            Session._prepare_first_rgb(session)
        self.assertEqual(session.capture.call_count, 3)
        self.assertEqual(close.call_count, 2)

    def test_stops_on_persistent_failure_or_physics_drift(self):
        for error, attempts in ((cameras.CameraUnavailable("invalid dimensions"), 3),
                                (cameras.RenderChangedPhysics("advanced physics"), 1)):
            with self.subTest(error=type(error).__name__):
                session = SimpleNamespace(products={}, capture=Mock(side_effect=error))
                with patch.object(cameras, "close_products") as close, self.assertRaises(type(error)):
                    Session._prepare_first_rgb(session)
                self.assertEqual(session.capture.call_count, attempts)
                self.assertEqual(close.call_count, attempts - 1)

    def test_valid_first_frame_needs_no_retry(self):
        session = SimpleNamespace(products={}, capture=Mock(return_value=frame()))
        with patch.object(cameras, "close_products") as close:
            Session._prepare_first_rgb(session)
        session.capture.assert_called_once_with("first_person")
        close.assert_not_called()
