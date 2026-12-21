import numpy as np


class Contacts:
    def __init__(self, dt):
        import omni.physx

        self.dt = dt
        self.events = []
        self.points = []
        self.names = {}
        self.report = omni.physx.get_physx_simulation_interface().subscribe_contact_report_events(self.read)

    def read(self, headers, points):
        from pxr import PhysicsSchemaTools

        for entry in headers:
            if not entry.num_contact_data:
                continue
            pair = []
            for actor in (entry.actor0, entry.actor1, entry.collider0, entry.collider1):
                if actor not in self.names:
                    self.names[actor] = str(PhysicsSchemaTools.intToSdfPath(actor))
                pair.append(self.names[actor])
            if not any(name.startswith("/World/") for name in pair):
                continue
            rows = points[entry.contact_data_offset:entry.contact_data_offset + entry.num_contact_data]
            point_forces = [abs(float(np.dot(row.impulse, row.normal))) / self.dt for row in rows]
            force = sum(point_forces)
            if force >= .025:
                self.events.append((pair, force))
            if any("GlassScreen" in name for name in pair):
                self.points.extend((pair, np.asarray(tuple(row.position)), value)
                                   for row, value in zip(rows, point_forces, strict=True) if value > 0)

    def pressed_button(self, inputs, hand_path="/Hand/"):
        # A contact manifold can span the bezel and an on-screen control.
        hand_points = [(point, force) for pair, point, force in self.points
                       if any(hand_path in name for name in pair)]
        for label, center in inputs.items():
            force = sum(force for point, force in hand_points
                        if np.all(abs(point - center) <= [.016, .014, .012]))
            if force >= .12:
                return label
        return None

    def force(self, first, second):
        return sum(force for pair, force in self.events
                   if any(first in name for name in pair) and any(second in name for name in pair))

    def reset(self):
        self.events.clear()
        self.points.clear()

    def close(self):
        self.report = None


