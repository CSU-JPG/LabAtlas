"""Physically grounded 3D optical illuminance model for Hioki FT3425 on Thorlabs QTH10/M photometry bench.

Simulates:
- True 3D inverse-square irradiance I_0 / r^2 from QTH10/M virtual source to Hioki FT3425 REF.LEVEL plane
- 9-ray disk bundle sampling across the Ø24 mm PTFE cosine diffuser dome
- Live PhysX raycasting (when inside Isaac Sim) + geometric iris baffle clipping for partial and full shadow occlusion
- JIS C 1609-1 Class AA cosine angular response + orientation-dependent dark-room background stray light
- Hioki FT3425 first-order temporal settling (tau=0.35 s), photodiode/ADC noise (sigma=0.12 lx), and 0.1 lx display quantization
"""
from __future__ import annotations

import math
import numpy as np


def _segment_aabb_hit(a: np.ndarray, b: np.ndarray, mn: np.ndarray, mx: np.ndarray) -> bool:
    d = b - a
    tmin, tmax = 0.0, 1.0
    for i in range(3):
        if abs(d[i]) < 1e-10:
            if a[i] < mn[i] or a[i] > mx[i]:
                return False
        else:
            inv = 1.0 / d[i]
            t1 = (mn[i] - a[i]) * inv
            t2 = (mx[i] - a[i]) * inv
            if t1 > t2:
                t1, t2 = t2, t1
            tmin = max(tmin, t1)
            tmax = min(tmax, t2)
            if tmin > tmax:
                return False
    return tmax >= 0.0 and tmin <= 1.0


class IlluminanceSensorModel:
    """Computes realistic Hioki FT3425 lux reading E(t) from 3D pose, 9-ray optics, PhysX occlusion, and sensor dynamics."""

    def __init__(self, cfg: dict):
        lay = cfg["layout"]
        ph = cfg["photometry"]
        self.filament = np.asarray(lay["lamp_filament_world_m"], dtype=float)
        self.aperture = np.asarray(lay["lamp_aperture_world_m"], dtype=float)
        self.baffle = np.asarray(lay["baffle_center_world_m"], dtype=float)
        self.baffle_r = float(lay["baffle_aperture_radius_m"])
        self.beam_dir = np.array([1.0, 0.0, 0.0], dtype=float)

        self.lamp_power_w = float(ph["lamp_power_w"])
        self.intensity_cd = float(ph["lamp_intensity_cd"])
        self.bg_lux = float(ph["background_illuminance_lx"])
        self.tau_s = float(ph["sensor_tau_s"])
        self.clearance_margin = float(ph["beam_clearance_margin_m"])
        self.diffuser_radius_m = float(ph.get("diffuser_radius_m", 0.012))
        self.noise_sigma_lx = float(ph.get("noise_sigma_lx", 0.12))

        # 9-point circular disk quadrature on the Ø24 mm cosine diffuser face (in local tangent plane)
        r_ring = self.diffuser_radius_m * 0.78
        self._disk_uv = [(0.0, 0.0)] + [
            (r_ring * math.cos(2.0 * math.pi * k / 8.0), r_ring * math.sin(2.0 * math.pi * k / 8.0))
            for k in range(8)
        ]

        self._rng = np.random.default_rng(3425)
        self.displayed_lux = self.bg_lux
        self.filtered_lux = self.bg_lux
        self.instant_lux = self.bg_lux
        self.transmission_frac = 0.0
        self.last_time_s: float | None = None
        self.history: list[tuple[float, float]] = []

        # Lazy PhysX scene-query interface (populated automatically when running inside Isaac Sim)
        self._physx_sq = None
        try:
            import omni.physx
            self._physx_sq = omni.physx.get_physx_scene_query_interface()
        except Exception:
            self._physx_sq = None

    def reset(self) -> None:
        self._rng = np.random.default_rng(3425)
        self.displayed_lux = self.bg_lux
        self.filtered_lux = self.bg_lux
        self.instant_lux = self.bg_lux
        self.transmission_frac = 0.0
        self.last_time_s = None
        self.history.clear()

    def _tangent_basis(self, normal: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        up = np.array([0.0, 0.0, 1.0]) if abs(float(normal[2])) < 0.9 else np.array([0.0, 1.0, 0.0])
        u = np.cross(up, normal)
        u /= max(1e-9, float(np.linalg.norm(u)))
        v = np.cross(normal, u)
        return u, v

    def _ray_clear_physx(self, origin: np.ndarray, target: np.ndarray) -> bool:
        """True if ray from lamp aperture to diffuser point hits no obstructing rigid body in PhysX."""
        if self._physx_sq is None:
            return True
        vec = target - origin
        dist = float(np.linalg.norm(vec))
        if dist < 0.03:
            return True
        direction = vec / dist
        # Keep the query within the optical path between instrument housings.
        start = tuple((origin + direction * 0.012).tolist())
        unit = tuple(direction.tolist())
        max_d = max(0.01, dist - 0.026)

        def instrument_surface(path):
            return "/LuxMeter/" in path or "Coll_LampQTH" in path

        try:
            hit = self._physx_sq.raycast_closest(start, unit, max_d, False)
            if not hit or not hit.get("hit", False):
                return True
            path = str(hit.get("collision", "") or hit.get("rigidBody", ""))
            if not instrument_surface(path):
                return False
            # A housing graze can be followed by a real blocker on the same ray.
            blocked = False

            def report(hit):
                nonlocal blocked
                blocked = not instrument_surface(str(hit.collision or hit.rigid_body))
                return not blocked

            self._physx_sq.raycast_all(start, unit, max_d, report, False)
            return not blocked
        except Exception:
            return True

    def check_beam_occlusion(
        self,
        sensor_xyz: np.ndarray,
        arm_link_boxes: list[tuple[np.ndarray, np.ndarray]],
        body_link_boxes: list[tuple[np.ndarray, np.ndarray]],
    ) -> tuple[bool, bool]:
        """Check if arm links enter the optical beam cone, or any robot link blocks lamp-to-sensor light."""
        p0 = self.aperture
        p1 = np.asarray(sensor_xyz, dtype=float)
        x_end = max(float(p1[0]) + 0.08, float(self.baffle[0]) + 0.10)
        dx_baf = max(1e-3, float(self.baffle[0] - self.filament[0]))

        # Full geometric beam cone from lamp aperture to sensor (+8 cm) for strict arm withdrawal check
        arm_hit = False
        for mn, mx in arm_link_boxes:
            if mx[0] < float(p0[0]) or mn[0] > x_end:
                continue
            xc = float(np.clip(0.5 * (mn[0] + mx[0]), float(p0[0]), x_end))
            r_cone = self.baffle_r * max(0.25, (xc - float(self.filament[0])) / dx_baf)
            dy = max(float(mn[1]) - float(p0[1]), 0.0, float(p0[1]) - float(mx[1]))
            dz = max(float(mn[2]) - float(p0[2]), 0.0, float(p0[2]) - float(mx[2]))
            if math.hypot(dy, dz) <= r_cone:
                arm_hit = True
                break

        # Direct lamp-to-sensor bundle (+clearance margin) for chassis/body occlusion
        r_probe = self.diffuser_radius_m + self.clearance_margin
        offsets = (
            np.array([0.0, 0.0, 0.0]),
            np.array([0.0, +r_probe, 0.0]),
            np.array([0.0, -r_probe, 0.0]),
            np.array([0.0, 0.0, +r_probe]),
            np.array([0.0, 0.0, -r_probe]),
        )
        body_hit = False
        for mn, mx in body_link_boxes:
            for off in offsets:
                if _segment_aabb_hit(p0, p1 + off, mn, mx):
                    body_hit = True
                    break
            if body_hit:
                break
        return arm_hit, body_hit

    def compute_instant_lux(
        self,
        sensor_xyz: np.ndarray,
        sensor_normal: np.ndarray,
        occluded: bool,
        occluder_boxes: list[tuple[np.ndarray, np.ndarray]] | None = None,
    ) -> tuple[float, float]:
        """9-ray inverse-square law I_0 * R(theta) / r^2 through the iris baffle & live PhysX occlusion."""
        s_pos = np.asarray(sensor_xyz, dtype=float)
        s_nrm = np.asarray(sensor_normal, dtype=float)
        n_len = float(np.linalg.norm(s_nrm))
        if n_len < 1e-9:
            return self.bg_lux, 0.0
        s_nrm = s_nrm / n_len

        # Realistic orientation-dependent ambient background in darkened lab_020:
        # horizontal facing matte TB4 backdrop -> bg_lux; tilted up toward dimmed ceiling -> +4.5 lx max
        up_facing = max(0.0, float(s_nrm[2]))
        ambient_lux = self.bg_lux + 4.5 * (up_facing ** 1.4)

        if s_pos[0] <= self.baffle[0] + 0.02:
            return ambient_lux, 0.0

        u_ax, v_ax = self._tangent_basis(s_nrm)
        total_lamp_lux = 0.0
        transmitted_rays = 0.0
        n_rays = len(self._disk_uv)

        for du, dv in self._disk_uv:
            pt = s_pos + du * u_ax + dv * v_ax
            vec_from_lamp = pt - self.filament
            dist = float(np.linalg.norm(vec_from_lamp))
            if dist < 0.08:
                continue
            u_ray = vec_from_lamp / dist

            # Cosine incidence + realistic JIS Class AA angular diffuser deviation (<1.5%)
            cos_inc = float(np.dot(s_nrm, -u_ray))
            if cos_inc <= 0.0:
                continue
            sin2 = max(0.0, 1.0 - cos_inc * cos_inc)
            ang_resp = cos_inc * (1.0 - 0.015 * sin2)

            # The diverging ray must clear the downstream face of the iris housing,
            # 3.6 mm beyond its authored center.
            iris_exit_x = self.baffle[0] + 0.0036
            t_baf = (iris_exit_x - self.filament[0]) / max(1e-9, vec_from_lamp[0])
            if t_baf <= 0.0 or t_baf >= 1.0:
                continue
            hit_baf = self.filament + t_baf * vec_from_lamp
            r_baf = float(math.hypot(hit_baf[1] - self.baffle[1], hit_baf[2] - self.baffle[2]))
            if r_baf >= self.baffle_r:
                continue

            # True 3D occlusion check per ray: PhysX raycast + geometric AABB boxes
            ray_blocked = False
            if self._physx_sq is not None:
                if not self._ray_clear_physx(self.aperture, pt):
                    ray_blocked = True
            if (not ray_blocked) and occluder_boxes:
                for mn, mx in occluder_boxes:
                    if _segment_aabb_hit(self.aperture, pt, mn, mx):
                        ray_blocked = True
                        break
            elif (not ray_blocked) and occluded and (occluder_boxes is None):
                ray_blocked = True

            if ray_blocked:
                continue

            transmitted_rays += 1
            total_lamp_lux += self.intensity_cd * ang_resp / (dist * dist)

        frac = transmitted_rays / n_rays
        lamp_lux = total_lamp_lux / n_rays
        return ambient_lux + lamp_lux, frac

    def update(
        self,
        time_s: float,
        sensor_xyz: np.ndarray,
        sensor_normal: np.ndarray,
        occluded: bool,
        occluder_boxes: list[tuple[np.ndarray, np.ndarray]] | None = None,
    ) -> dict:
        inst, frac = self.compute_instant_lux(sensor_xyz, sensor_normal, occluded, occluder_boxes=occluder_boxes)
        self.instant_lux = inst
        self.transmission_frac = frac

        if self.last_time_s is None:
            self.filtered_lux = inst
        else:
            dt = max(0.0, float(time_s) - self.last_time_s)
            alpha = 1.0 - math.exp(-dt / max(1e-3, self.tau_s))
            self.filtered_lux += alpha * (inst - self.filtered_lux)
        self.last_time_s = float(time_s)

        # Realistic Hioki FT3425 silicon photodiode repeatability noise + 0.1 lx quantization (2000 lx range)
        noisy = max(0.0, self.filtered_lux + float(self._rng.normal(0.0, self.noise_sigma_lx)))
        self.displayed_lux = round(noisy, 1)

        # Track last 1.0 s window for stability indicator on the device screen
        self.history.append((self.last_time_s, self.displayed_lux))
        cutoff = self.last_time_s - 1.0
        while len(self.history) > 2 and self.history[0][0] < cutoff:
            self.history.pop(0)
        vals = [v for _, v in self.history]
        span = (max(vals) - min(vals)) if len(vals) >= 10 else 999.0
        stable = bool((self.last_time_s - self.history[0][0]) >= 0.8 and span <= 2.0)

        return {
            "instant_lux": round(float(self.instant_lux), 2),
            "displayed_lux": round(float(self.displayed_lux), 1),
            "background_lux": self.bg_lux,
            "lamp_power_w": self.lamp_power_w,
            "transmission_frac": round(float(self.transmission_frac), 3),
            "occluded": bool(occluded or self.transmission_frac < 0.95),
            "stable": stable,
        }
