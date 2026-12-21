import numpy as np

from . import asset_geometry as eq


class Measurements:
    def _observe_key(self, group, key, now, objects):
        spec = self.meta["timers"][group][key]
        travel = spec["button_center_z"]-objects[group+"_"+key+"_button"]["position_m"][2]
        down = self.key_down[group]
        edges = self.key_edges[group][key]
        if down[key]:
            down[key] = travel > eq.TIMER_RELEASE
        elif travel >= eq.TIMER_TRIP:
            down[key] = True
            edges.append(now)
            contact = any(
                stamp >= now-.025 and spec["button"] in pair and
                any(prim.endswith(("/left_fingertip", "/right_fingertip")) for prim in pair)
                for pair, stamp in self.contacts.last.items()
            )
            if not contact:
                self.failures.append(f"{group} {key} switched without fingertip contact")
        return edges

    def _observe_placement(self, group, index, now, cup):
        info = self.meta["objects"][group+"_beaker"]
        placement = self.placements[group]
        position = np.asarray(cup["position_m"])
        goal = np.asarray(info["rack_position_m"])
        error = np.linalg.norm(position[:2]-goal[:2])
        # A tilted glass foot meets the water before its center does.
        tilt_sine_half = min(1., np.linalg.norm(cup["quaternion_wxyz"][1:3]))
        tilt = 2.*np.arcsin(tilt_sine_half)
        foot = position[2]-eq.BEAKER_FOOT_RADIUS*np.sin(tilt)
        if error < .012 and foot <= info["bath_surface_z"] and "immersed_s" not in placement:
            placement["immersed_s"] = now
        if position[2] > info["home_position_m"][2]+.003 and "released_s" not in placement:
            placement["peak_lifted_tilt_deg"] = max(placement.get("peak_lifted_tilt_deg", 0.),
                                                     float(np.rad2deg(tilt)))
        if error < .012 and "immersed_s" in placement and "released_s" not in placement:
            clearance = float(foot-goal[2])
            placement["minimum_foot_to_rack_m"] = min(placement.get("minimum_foot_to_rack_m", clearance),
                                                       clearance)
        support = f"/World/Experiment/bath/Collision/Well{index}/Support"
        contact = any(stamp >= now-.025 and info["root"] in pair
                      and any(prim.startswith(support) for prim in pair)
                      for pair, stamp in self.contacts.last.items())
        settled = (error < .003 and abs(position[2]-goal[2]) < .001
                   and np.linalg.norm(cup["linear_velocity_mps"]) < .015
                   and tilt < np.deg2rad(3.))
        if settled and contact and "seated_s" not in placement:
            placement["seated_s"] = now
        finger_contact = any(
            stamp >= now-.025 and info["root"] in pair and
            any(prim.endswith(("/left_fingertip", "/right_fingertip")) for prim in pair)
            for pair, stamp in self.contacts.last.items()
        )
        stable = settled and not finger_contact and "seated_s" in placement
        angular_speed = np.linalg.norm(cup["angular_velocity_radps"])
        placement["currently_seated"] = bool(stable and angular_speed < .10 and "released_s" in placement)
        if "position_m" not in placement:
            # A cup can momentarily have a low velocity during its first
            # recoil from the rack. Observe continuous stability after release.
            if stable and angular_speed < .10:
                first_stable = self.placement_stable_since.setdefault(group, now)
                if now-first_stable >= .10:
                    placement.update(released_s=first_stable, position_m=position.tolist(),
                                     center_error_m=float(error), currently_seated=True)
            else:
                self.placement_stable_since.pop(group, None)
        if "position_m" in placement:
            drift = float(np.linalg.norm(position-placement["position_m"]))
            self.cup_drift[group] = max(drift,self.cup_drift[group])
        return placement
