"""Lockstep binocular capture and RTX dynamic texture upload."""
import carb
import numpy as np
import omni.replicator.core as rep
import omni.ui as ui
from pxr import Sdf

from .microscope_scene import CAMERAS, TEXTURE_INPUT


_LEVELS = np.arange(256, dtype=np.float64) / 255.
_LINEAR = np.where(_LEVELS <= .04045, _LEVELS / 12.92, ((_LEVELS + .055) / 1.055) ** 2.4)
SRGB_TO_LINEAR_U8 = np.rint(255. * _LINEAR).astype(np.uint8)


def upload_lcd(provider, frame):
    # DynamicTextureProvider samples the upload as linear RGBA. RGB annotations
    # are sRGB, so upload linear pixels while keeping the captured images intact.
    linear = frame.copy()
    linear[:, :, :3] = SRGB_TO_LINEAR_U8[frame[:, :, :3]]
    height, width = linear.shape[:2]
    provider.set_data_array(linear.ravel(), [width, height])


class MicroscopeMonitor:
    def __init__(self, stage, resolution, lcd_channel="stereo"):
        if lcd_channel not in ("stereo", "left", "right"):
            raise ValueError(f"Unknown LCD channel: {lcd_channel}")
        carb.settings.get_settings().set("/rtx/post/dof/enabled", True)
        self.width, self.height = resolution
        self.lcd_channel = lcd_channel
        self.products = [rep.create.render_product(channel, resolution) for channel in CAMERAS]
        self.views = [rep.AnnotatorRegistry.get_annotator("rgb") for _ in CAMERAS]
        for view, product in zip(self.views, self.products):
            view.attach([product])

        self.provider = ui.DynamicTextureProvider("labatlas_microscope_monitor")
        texture_name = ("labatlas_microscope_monitor" if lcd_channel == "stereo"
                        else "labatlas_microscope_hdmi")
        self.lcd_provider = (self.provider if lcd_channel == "stereo"
                             else ui.DynamicTextureProvider(texture_name))
        mode = stage.GetAttributeAtPath(TEXTURE_INPUT)
        if not mode:
            raise RuntimeError("The configured LCD is missing its texture input")
        mode.Set(Sdf.AssetPath(f"dynamic://{texture_name}"))
        mode.GetPrim().GetAttribute("inputs:sourceColorSpace").Set("raw")

        self.panel = np.zeros((2 * self.height, 2 * self.width, 4), dtype=np.uint8)
        self.panel[:, :, 3] = 255
        self.lcd_frame = self.panel if lcd_channel == "stereo" else np.zeros(
            (self.height, self.width, 4), dtype=np.uint8
        )
        self.lcd_frame[:, :, 3] = 255
        self.publish(self.panel)
        if lcd_channel != "stereo":
            upload_lcd(self.lcd_provider, self.lcd_frame)

    def publish(self, panel):
        upload_lcd(self.provider, panel)

    def capture(self, dt=0.0, subframes=1, pause_timeline=True, render_step=None):
        if render_step is None:
            rep.orchestrator.step(delta_time=dt, rt_subframes=subframes, pause_timeline=pause_timeline)
        else:
            render_step(rep.orchestrator, subframes)
        expected = (self.height, self.width)
        images = [np.asarray(view.get_data()) for view in self.views]
        if any(image.shape[:2] != expected or image.ndim != 3 for image in images):
            raise RuntimeError(f"Binocular render products not ready: {[image.shape for image in images]}")
        left, right = (image[:, :, :3].copy() for image in images)
        top = self.height // 2
        self.panel[top:top + self.height, :self.width, :3] = left
        self.panel[top:top + self.height, self.width:, :3] = right
        self.publish(self.panel)
        if self.lcd_channel != "stereo":
            self.lcd_frame[:, :, :3] = left if self.lcd_channel == "left" else right
            upload_lcd(self.lcd_provider, self.lcd_frame)
        return left, right

    def close(self):
        for view, product in zip(self.views, self.products):
            view.detach([product])
            product.destroy()
