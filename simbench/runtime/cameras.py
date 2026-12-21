"""Capture and calibrate cameras authored in the source USD stage."""

import base64
import io
import math

from .camera_wire import SIZE, DEPTH_CEILING_M
from .timing import render_phase


DEFAULT_RT2_BOUNCES = 48
FREE_CAMERA = "free_camera"
ORBIT_RANGES = {"azimuth_deg": (0., 360.), "elevation_deg": (0., 80.), "distance_m": (.45, 1.8)}


class CameraUnavailable(RuntimeError):
    """A frame failed while the simulator remained at the same physical time."""


class RenderChangedPhysics(RuntimeError):
    """The paused physical state cannot be trusted after rendering."""


def _affine_pose(transform):
    import numpy as np

    pose = np.asarray(transform, dtype=float).T.copy()
    bottom = (0., 0., 0., 1.)
    if not np.allclose(pose[3], bottom, atol=1e-9, rtol=0):
        raise RuntimeError("Camera transform is not affine")
    pose[3] = bottom
    return pose


def matrices(stage, camera_path, resolution=SIZE):
    """Convert USD row vectors into OpenCV column vectors."""
    import numpy as np
    from pxr import Usd, UsdGeom
    cam = UsdGeom.Camera.Get(stage, camera_path)
    lens = cam.GetCamera(Usd.TimeCode.Default())
    if (lens.focalLength <= 0 or lens.horizontalAperture <= 0
            or lens.verticalAperture <= 0):
        raise RuntimeError("Invalid calibration")
    width, height = resolution
    fx = width * lens.focalLength / lens.horizontalAperture
    fy = height * lens.focalLength / lens.verticalAperture
    k = [[fx, 0., width/2], [0., fy, height/2], [0., 0., 1.]]
    pose = _affine_pose(UsdGeom.XformCache().GetLocalToWorldTransform(cam.GetPrim()))
    # USD asset references can contribute unit scale; remove scale while
    # preserving the actual origin and rejecting shear/reflections.
    axes = pose[:3,:3]
    scale = np.linalg.norm(axes, axis=0)
    if not np.isfinite(pose).all() or not np.all(scale > 0):
        raise RuntimeError("Invalid camera world transform")
    pose[:3,:3] = axes / scale
    rot = pose[:3,:3]
    if not np.allclose(rot.T @ rot, np.eye(3), atol=1e-6) or np.linalg.det(rot) < 0:
        raise RuntimeError("Camera calibration requires proper orthogonal axes")
    pose[:3,3] *= UsdGeom.GetStageMetersPerUnit(stage)
    cv_from_gl = np.diag([1., -1., -1., 1.])
    extrinsic = cv_from_gl @ np.linalg.inv(pose)
    return {
        "intrinsic_cv": k,
        "extrinsic_cv": extrinsic[:3].tolist(),
        "cam2world_gl": pose.tolist(),
        "image_size": [width, height],
    }


def camera_specs(stage, cameras, mounted, sizes=None):
    import numpy as np
    from pxr import Usd, UsdGeom
    out = {}
    for name, path in cameras.items():
        size = SIZE if sizes is None else sizes[name]
        metadata = matrices(stage, path, size)
        cam = UsdGeom.Camera.Get(stage, path)
        clip = cam.GetCamera(Usd.TimeCode.Default()).clippingRange
        unit = UsdGeom.GetStageMetersPerUnit(stage)
        depth_range = [float(clip.GetMin())*unit, min(float(clip.GetMax())*unit, DEPTH_CEILING_M)]
        if name in mounted:
            # All public wrist cameras are authored as direct children of their mount.
            parent = cam.GetPrim().GetParent()
            pose = _affine_pose(UsdGeom.Xformable(cam.GetPrim()).GetLocalTransformation())
            rotation = pose[:3,:3]
            pose[:3,:3] = rotation / np.linalg.norm(rotation, axis=0)
            pose[:3,3] *= unit
            mount = {"type": "link", "parent_link": parent.GetName(),
                     "link_T_cam_cv": (pose @ np.diag([1., -1., -1., 1.])).tolist()}
        else:
            mount = {"type": "static", "extrinsic_cv": metadata["extrinsic_cv"],
                     "cam2world_gl": metadata["cam2world_gl"]}
        out[name] = {
            "intrinsic_cv": metadata["intrinsic_cv"], "image_size": list(size),
            "depth": True, "depth_range_m": depth_range, "mount": mount,
        }
    return out



def recording_settings(setup):
    """Read the render profile used by the frozen task."""
    settings = setup.get("recording_settings")
    if settings is not None:
        return settings
    if setup.get("use_recording_render", True):
        return setup.get("render") or {}
    return {}


def apply_recording_settings(settings):
    """Use the task recorder's RTX settings for every camera product."""
    if not settings:
        return
    import carb

    registry = carb.settings.get_settings()
    for key, value in settings.items():
        if isinstance(value, list):
            registry.set_float_array(key, value)
        else:
            registry.set(key, value)


class OrbitCamera:
    """A render-only camera aimed near the task's authored views."""
    def __init__(self, session, calibration):
        import numpy as np

        self.session = session
        self.stage = session.stage
        self.source = session.cameras["first_person"]
        self.cameras = {FREE_CAMERA: "/World/LabAtlasInspectionCamera"}
        self.orbit_products = {}
        self.intrinsics = calibration["first_person"]["intrinsic_cv"]
        main = np.asarray(matrices(self.stage, self.source)["cam2world_gl"])
        main_eye, main_dir = main[:3, 3], -main[:3, 2]
        center = main_eye + 0.8 * main_dir
        if "observer" in session.cameras:
            other = np.asarray(matrices(self.stage, session.cameras["observer"])["cam2world_gl"])
            other_eye, other_dir = other[:3, 3], -other[:3, 2]
            rays = np.column_stack((main_dir, -other_dir))
            distance, _, rank, _ = np.linalg.lstsq(rays, other_eye - main_eye, rcond=None)
            if rank == 2 and .15 <= distance[0] <= 2.5 and -.1 <= distance[1] <= 2.5:
                center = main_eye + distance[0] * main_dir
        self.local_target = main[:3, :3].T @ (center - main_eye)
        self.transform = None

    def _create(self):
        from pxr import Gf, UsdGeom

        path = self.cameras[FREE_CAMERA]
        source = UsdGeom.Camera.Get(self.stage, self.source).GetPrim()
        camera = UsdGeom.Camera.Define(self.stage, path)
        recorded = getattr(self.session, "use_recorded_camera_exposure", False)
        for name in (
            "focalLength", "horizontalAperture", "verticalAperture", "exposure",
            "exposure:fStop", "exposure:iso", "exposure:time", "exposure:responsivity",
        ):
            attr = source.GetAttribute(name)
            # An authored schema default enables physical exposure in RTX.
            if not attr or (recorded and not attr.HasAuthoredValueOpinion()):
                continue
            if (value := attr.Get()) is not None:
                camera.GetPrim().CreateAttribute(name, attr.GetTypeName()).Set(value)
        unit = UsdGeom.GetStageMetersPerUnit(self.stage)
        camera.CreateClippingRangeAttr().Set(Gf.Vec2f(.015 / unit, 30. / unit))
        self.transform = camera.MakeMatrixXform()
        camera.SetResetXformStack(True)

    def refresh_visuals(self):
        self.session.refresh_visuals()

    def capture(self, view):
        import carb
        import numpy as np
        import omni.physx
        from pxr import Gf, Usd, UsdGeom

        self.refresh_visuals()
        main = np.asarray(matrices(self.stage, self.source)["cam2world_gl"])
        target = main[:3, 3] + main[:3, :3] @ self.local_target
        azimuth, elevation = map(math.radians, (view["azimuth_deg"], view["elevation_deg"]))
        r = view["distance_m"]
        eye = target + r * np.array([
            math.cos(elevation) * math.cos(azimuth),
            math.cos(elevation) * math.sin(azimuth),
            math.sin(elevation),
        ])
        unit = UsdGeom.GetStageMetersPerUnit(self.stage)
        if omni.physx.get_physx_scene_query_interface().overlap_sphere_any(
                .03 / unit, carb.Float3(*(eye / unit).tolist())):
            raise CameraUnavailable("Free camera position intersects scene geometry")
        with Usd.EditContext(self.stage, self.stage.GetSessionLayer()):
            if self.transform is None:
                self._create()
            transform = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*(eye / unit).tolist()),
                                                Gf.Vec3d(*(target / unit).tolist()),
                                                Gf.Vec3d(0., 0., 1.)).GetInverse()
            self.transform.Set(transform)
        return capture(self, FREE_CAMERA, render_step=self.session._render, warmup_subframes=24,
                       isolated_products=self.orbit_products)

    def close(self):
        close_products(self.orbit_products)

def encode_depth(values, meters_per_unit, depth_range_m, resolution=SIZE):
    import numpy as np
    data = np.asarray(values)
    width, height = resolution
    if data.shape == (height, width, 1):
        data = data[..., 0]
    if data.shape != (height, width):
        raise RuntimeError(f"Depth sensor returned shape {data.shape}; expected {height}×{width}")
    data = data.astype("<f4", copy=True)
    data *= meters_per_unit
    lo, hi = depth_range_m
    mask = np.isfinite(data) & (data > 0) & (data >= lo) & (data <= hi)
    data[~mask] = 0.
    return data.tobytes(order="C")


def capture(session, camera, depth="none", *, trace=None, render_step=None, warmup_subframes=8,
            resolution=SIZE, isolated_products=None):
    """Render a source camera without stepping the simulation."""
    camera_path = session.cameras.get(camera)
    if camera_path is None or depth not in ("none", "last"):
        raise ValueError("Unsupported camera or depth mode")
    from isaacsim.core.simulation_manager import SimulationManager as SM

    time = float(SM.get_simulation_time())
    try:
        return _capture(session, camera, depth, trace=trace, render_step=render_step,
                        warmup_subframes=warmup_subframes, resolution=resolution,
                        isolated_products=isolated_products)
    except RenderChangedPhysics:
        raise
    except (RuntimeError, ValueError, OSError) as exc:
        if not math.isclose(float(SM.get_simulation_time()), time, rel_tol=0., abs_tol=1e-7):
            raise RenderChangedPhysics("Failed camera capture changed physical time") from exc
        raise CameraUnavailable(f"Could not capture {camera}/{depth}") from exc


def _capture(session, camera, depth, *, trace, render_step, warmup_subframes, resolution, isolated_products):
    camera_path = session.cameras[camera]
    frame, raw_depth = _render_frame(
        session, camera, depth, trace=trace, render_step=render_step,
        warmup_subframes=warmup_subframes, resolution=resolution,
        isolated_products=isolated_products, settle_view=isolated_products is not None,
    )
    if camera == FREE_CAMERA and not frame.any():
        raise CameraUnavailable("Free camera returned a black frame")
    result = matrices(session.stage, camera_path, resolution)
    result.update(mime_type="image/png", data_b64=base64.b64encode(_png(frame)).decode("ascii"))
    if depth == "last":
        from pxr import UsdGeom

        unit = UsdGeom.GetStageMetersPerUnit(session.stage)
        packed = encode_depth(raw_depth, unit, session.camera_specs[camera]["depth_range_m"], resolution)
        result["depth"] = {"data_b64": base64.b64encode(packed).decode("ascii"),
                           "dtype": "<f4", "shape": list(resolution[::-1]), "unit": "m", "invalid": 0}
    if trace is not None:
        trace("capture_done")
    return result


def capture_recording(session, camera, products, *, resolution, render_step):
    path = getattr(session, "publication_camera", None) or session.cameras.get(camera)
    if not path:
        raise CameraUnavailable("Recording camera is unavailable")
    frame, _ = _render_frame(
        session, camera, "none", trace=None, render_step=render_step,
        warmup_subframes=24, resolution=resolution, isolated_products=products,
        camera_path=path,
    )
    if all(low == high for low, high in zip(frame.min(axis=(0, 1)), frame.max(axis=(0, 1)))):
        raise CameraUnavailable("Recording frame contains no scene detail")
    if (lut := getattr(session, "publication_rgb_lut", None)) is not None:
        frame = lut[frame]
    return _png(frame, compress_level=1)


def _png(frame, *, compress_level=6):
    from PIL import Image

    with io.BytesIO() as png:
        Image.fromarray(frame).save(png, format="PNG", compress_level=compress_level)
        return png.getvalue()


def _render_frame(session, camera, depth, *, trace, render_step, warmup_subframes, resolution,
                  isolated_products=None, settle_view=False, camera_path=None):
    import numpy as np
    import omni.physx
    import omni.replicator.core as rep
    from isaacsim.core.simulation_manager import SimulationManager as SM

    width, height = resolution
    camera_path = session.cameras[camera] if camera_path is None else camera_path
    products = session.products if isolated_products is None else isolated_products
    time = float(SM.get_simulation_time())

    def mark(phase):
        if trace is not None:
            trace(phase)

    with render_phase():
        mark("render_product")
        need_depth = depth == "last"
        existing = products.get(camera)
        if existing is not None and need_depth and existing[2] is None:
            # Attach the depth AOV before the new product's first render.
            rgb, product, _ = products.pop(camera)
            rgb.detach(product)
            product.destroy()
            existing = None
        if existing is None:
            rep.orchestrator.set_capture_on_play(False)
            product = rep.create.render_product(camera_path, resolution, force_new=True)
            rgb = rep.AnnotatorRegistry.get_annotator("rgb")
            rgb.attach(product)
            depth_annotator = None
            if need_depth:
                mark("attach_depth")
                depth_annotator = rep.AnnotatorRegistry.get_annotator("distance_to_image_plane")
                depth_annotator.attach(product)
            products[camera] = rgb, product, depth_annotator
            subframes = warmup_subframes
        else:
            rgb, product, depth_annotator = existing
            subframes = warmup_subframes if settle_view else 2

        # Keep render products active across captures. Disabling Hydra updates repeatedly
        # recreates RTX view resources when switching between the fixed and free cameras.
        mark("refresh_visuals")
        session.refresh_visuals()
        if getattr(session, "sync_camera_usd", True):
            omni.physx.get_physx_interface().update_transformations(False, True, False, False)
        raw_depth = None
        attempts = 4 if existing is None or need_depth else 1
        for _ in range(attempts):
            mark("render_step")
            if render_step is None:
                rep.orchestrator.step(delta_time=0.0, rt_subframes=subframes, pause_timeline=False)
            else:
                render_step(rep.orchestrator, subframes)
            if not math.isclose(float(SM.get_simulation_time()), time, rel_tol=0., abs_tol=1e-7):
                raise RenderChangedPhysics("Camera capture advanced physical time")

            if need_depth:
                mark("read_depth")
                raw_depth = np.asarray(depth_annotator.get_data())
            mark("read_rgb")
            frame = np.asarray(rgb.get_data())
            rgb_ready = frame.ndim == 3 and frame.shape[:2] == (height, width) and frame.shape[2] >= 3
            depth_ready = not need_depth or raw_depth.shape in ((height, width), (height, width, 1))
            if rgb_ready and depth_ready:
                return frame[:, :, :3].astype(np.uint8), raw_depth
            subframes = max(8, subframes)

        if not rgb_ready:
            raise RuntimeError(f"RGB sensor returned {frame.shape}, expected {height}×{width} RGB")
        raise RuntimeError(f"Depth sensor returned {raw_depth.shape}, expected {height}×{width}")


def close_products(products):
    for rgb, product, depth in products.values():
        if depth is not None:
            depth.detach(product)
        rgb.detach(product)
        product.destroy()
    products.clear()


def render_without_physics(orchestrator, timeline, physics_time, subframes):
    """Capture on the standalone owner's thread while both clocks are frozen."""
    before_timeline = float(timeline.get_current_time())
    before_physics = float(physics_time())

    def unchanged():
        if (timeline.is_playing()
                or not math.isclose(float(timeline.get_current_time()), before_timeline, rel_tol=0, abs_tol=1e-7)
                or not math.isclose(float(physics_time()), before_physics, rel_tol=0, abs_tol=1e-7)):
            raise RenderChangedPhysics("Camera render changed the paused timeline or physics time")

    unchanged()
    timeline.commit()
    unchanged()
    try:
        with render_phase():
            orchestrator.step(delta_time=0.0, rt_subframes=subframes, pause_timeline=False)
    finally:
        unchanged()
