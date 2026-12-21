"""Evaluate circuit milestones from measured immersion, connectivity and needle pose."""

from model.circuit import BRIDGE, PADS


class Checks:
    steps=("electrodes","bridge_seated","open_reading","closed_reading","bridge_removed","final_reading")

    def __init__(self,hz,rim):
        self.hold_ticks=round(.5*hz)
        self.rim=rim
        self.done={}
        self.latest={}
        self.streaks = dict.fromkeys(self.steps, 0)
        self.wired_bridge_seen = False

    def update(self,row,wet_faces):
        if len(self.done)==len(self.steps):
            return
        circuit=row["circuit"]
        divisions=row["needle"]["divisions"]
        electrodes=tuple(row["electrode_cups"])==("ZincCup","CopperCup")
        electrodes &= all(ends[0][2]>self.rim+.002 for ends in row["electrode_ends"])
        ionic=circuit["ionic_path_closed"]
        wired=circuit["p115_wiring"]
        bridge_clear=min(tip[2] for tip in row["bridge_tips_m"])>self.rim+.005
        held={part for pair in row["contacts"] for part in pair
              if any(part.startswith(p+"/") for p in PADS)}
        touched={part for pair in row["contacts"] if any(part in held for part in pair)
                 for part in pair if part not in held}
        touching_bridge=any(part.startswith(BRIDGE+"/") for part in touched)
        touching_electrode=any(part.startswith(("/World/ZincElectrode/","/World/CopperElectrode/")) for part in touched)
        touching_wire=any(part.startswith(("/World/ZincClip/","/World/ComClip/","/World/CopperClip/","/World/G1Clip/")) for part in touched)
        open_wire=sum(bool(items) for items in circuit["qualified_contacts"].values())==0

        if not (wired and electrodes):
            self.wired_bridge_seen = False
        elif ionic:
            self.wired_bridge_seen = True
        removed = self.wired_bridge_seen and wired and electrodes and bridge_clear and not ionic
        conditions = {
            "electrodes": electrodes and not touching_electrode,
            "bridge_seated": electrodes and ionic and not touching_bridge,
            "open_reading": electrodes and ionic and open_wire and abs(divisions) < 1.,
            "closed_reading": electrodes and ionic and wired and not touching_wire and divisions > 1.5
                              and abs(divisions - circuit["commanded_divisions"]) < 1.,
            "bridge_removed": removed,
            "final_reading": removed and abs(divisions) < 1.,
        }
        sample = {"time_s": row["time_s"], "meter_divisions": divisions,
                  "simulated_coil_current_a": circuit["coil_current_A"],
                  "simulated_charge_c": row["chemistry"]["charge_C"], "electrode_cups": row["electrode_cups"],
                  "bridge_cups": row["bridge_cups"], "complete_wiring": wired,
                  "wet_face_triangles": wet_faces, "wired_bridge_seen": self.wired_bridge_seen}
        for step, valid in conditions.items():
            if step in self.done:
                continue
            self.streaks[step] = self.streaks[step] + 1 if valid else 0
            self.latest[step] = dict(sample, stable_ticks=self.streaks[step])
            if self.streaks[step] >= self.hold_ticks:
                print(f"{step}: {row['time_s']:.3f} s, {divisions:.3f} divisions", flush=True)
                self.done[step] = self.latest[step]

    def result(self):
        checks = {}
        for step in self.steps:
            passed = step in self.done
            evidence = self.done.get(step, self.latest.get(step, {}))
            checks[step] = {"passed": passed, "evidence": {**evidence, "status": "passed" if passed else "failed"}}
        return {"scoring_policy": "independent_progress",
                "success": all(row["passed"] for row in checks.values()), "scoring_checks": checks}
