"""Instantaneous quasi-steady Daniell cell and J0409 circuit from physical observations."""
from dataclasses import dataclass, fields
from math import isfinite, log, pi
from typing import Mapping

import numpy as np


@dataclass(frozen=True)
class Lead:
    first_clip: str
    second_clip: str
    first_crimp_ok: bool
    second_crimp_ok: bool
    wire_intact: bool


@dataclass(frozen=True)
class CellParameters:
    standard_emf_V: float = 1.10
    temperature_K: float = 298.15
    zinc_ion_activity: float = 1.
    copper_ion_activity: float = 1.
    bridge_length_m: float = 2*.117 + pi*.025
    gel_radius_m: float = .0067
    effective_conductivity_S_m: float = 29.8
    additional_series_ohm: float = 0.
    coil_ohm: float = 100.
    series_G1_ohm: float = 2400.
    full_scale_A: float = .000300
    divisions_per_side: float = 30.
    accuracy_fraction_full_scale: float = .025

    def __post_init__(self):
        for field in fields(self):
            value = getattr(self, field.name)
            if not isfinite(value) or value < 0 or (not value and field.name != "additional_series_ohm"):
                raise ValueError(f"Invalid circuit parameter {field.name}: {value}")

    @property
    def emf_V(self):
        # Zn + Cu(II) -> Zn(II) + Cu; two electrons transfer per reaction.
        return self.standard_emf_V + 8.31446261815324*self.temperature_K/(2*96485.33212331002) * (
            log(self.copper_ion_activity) - log(self.zinc_ion_activity))

    @property
    def bridge_resistance_ohm(self):
        return self.bridge_length_m / (pi*self.gel_radius_m**2*self.effective_conductivity_S_m)


CONDUCTORS = ("Zn", "Cu", "COM", "G0", "G1")
CUPS = {"ZincCup", "CopperCup"}


def _reachable(start, branches):
    visited = {start}
    pending = [start]
    while pending:
        node = pending.pop()
        for i,j,_ in branches:
            if node in (i,j):
                other = j if node == i else i
                if other not in visited:
                    visited.add(other)
                    pending.append(other)
    return visited


def solve_cell(contacts, leads: Mapping[str, Lead], *, electrode_cups, bridge_cups,
               parameters=CellParameters(), meter_path="/World/Meter"):
    """Solve one physical tick. Contacts are simultaneous, filtered USD collider path pairs.

    electrode_cups gives (cup of Zn, cup of Cu); bridge_cups gives the cup at each tip.
    A dry or outside end is None. A partially built scene may supply zero or one lead.
    Return commanded_divisions for Meter.command_divisions; acquire its actual reading with Meter.read.
    """
    if len(electrode_cups) != 2 or len(bridge_cups) != 2 or any(
            c is not None and c not in CUPS for c in (*electrode_cups, *bridge_cups)):
        raise ValueError("Provide two cup IDs or None for electrode and bridge tips")
    if len(leads)>2:
        raise ValueError("P115 has two independent leads")
    metal = {"/World/ZincElectrode/Collision/Sheet": "Zn",
             "/World/CopperElectrode/Collision/Sheet": "Cu"}
    metal.update({meter_path+"/Body/Terminals/"+name+"/Post":name for name in ("COM","G0","G1")})
    clips = [path for lead in leads.values() for path in (lead.first_clip,lead.second_clip)]
    if len(clips)!=len(set(clips)) or any(not path.startswith("/") for path in clips):
        raise ValueError("Provide a distinct absolute prim path for each clamp")
    jaws = {}
    witnesses = {clip:{"Base":set(),"Lever":set()} for clip in clips}
    for clip in clips:
        for part in ("Base","Lever"):
            for face in ("Nose","Teeth"):
                jaws[f"{clip}/{part}/{face}"] = (clip,part)
    for a,b in contacts:
        for jaw,target in ((a,b),(b,a)):
            if jaw in jaws and target in metal:
                clip,part = jaws[jaw]
                witnesses[clip][part].add(metal[target])
    qualified = {clip:jaw["Base"] & jaw["Lever"] for clip,jaw in witnesses.items()}

    # Each clamped metal-body connection and each continuous lead has negligible
    # resistance at the J0409 scale. Collapse those nodes before the resistor solve.
    roots = {node:node for node in CONDUCTORS}
    def connect(nodes):
        attached = {roots[n] for n in nodes}
        if len(attached)>1:
            merged = min(attached)
            for node in roots:
                if roots[node] in attached:
                    roots[node] = merged
    for nodes in qualified.values():
        connect(nodes)
    wiring = {}
    for name,lead in leads.items():
        flags = (lead.first_crimp_ok, lead.second_crimp_ok, lead.wire_intact)
        if not all(isinstance(v,(bool,np.bool_)) for v in flags):
            raise ValueError(f"Lead {name} requires three measured boolean continuity flags")
        left,right = qualified[lead.first_clip],qualified[lead.second_clip]
        complete = bool(all(flags) and left and right)
        if complete:
            connect(left | right)
        wiring[name] = dict(first_targets=sorted(left), second_targets=sorted(right),
                            first_crimp_ok=bool(flags[0]), second_crimp_ok=bool(flags[1]),
                            wire_intact=bool(flags[2]), conductive_between_targets=complete)

    def exact_lead(name, endpoints):
        lead = wiring.get(name)
        if not lead or not lead["conductive_between_targets"]:
            return False
        observed = (lead["first_targets"],lead["second_targets"])
        return all(len(items)==1 for items in observed) and {items[0] for items in observed}==endpoints
    p115_wiring = exact_lead("black",{"Zn","COM"}) and exact_lead("red",{"Cu","G1"})

    p = parameters
    branches = [(roots["G0"],roots["COM"],p.coil_ohm), (roots["G1"],roots["G0"],p.series_G1_ohm)]
    zn,cu = roots["Zn"],roots["Cu"]
    external = cu in _reachable(zn,branches)
    electrodes_wet = tuple(electrode_cups)==("ZincCup","CopperCup")
    bridge_wet = set(bridge_cups)==CUPS
    ionic = electrodes_wet and bridge_wet
    emf = p.emf_V
    internal = p.bridge_resistance_ohm+p.additional_series_ohm
    voltage,source_current,coil_current = None,0.,0.
    if ionic:
        if zn == cu:
            voltage,source_current = 0.,emf/internal
        elif external:
            # Norton equivalent. V(Cu)-V(Zn) is positive for standard Daniell discharge.
            connected = _reachable(zn,branches)
            nodes = sorted(connected-{zn})
            index = {node:i for i,node in enumerate(nodes)}
            G = np.zeros((len(nodes),len(nodes)))
            rhs = np.zeros(len(nodes))
            for first,second,resistance in [*branches,(zn,cu,internal)]:
                if first==second or first not in connected:
                    continue
                g = 1./resistance
                for a,b in ((first,second),(second,first)):
                    if a!=zn:
                        G[index[a],index[a]]+=g
                        if b!=zn:
                            G[index[a],index[b]]-=g
            rhs[index[cu]] = emf/internal
            values = np.linalg.solve(G,rhs)
            potentials = {zn:0.,**{node:float(values[i]) for node,i in index.items()}}
            voltage = potentials[cu]
            source_current = (emf-voltage)/internal
            coil_current = (potentials.get(roots["G0"],0.)-potentials.get(roots["COM"],0.))/p.coil_ohm
        else:
            voltage = emf

    electrodes = {zn,cu}
    if zn==cu:
        mode="electrode_short"
    elif {roots["COM"],roots["G0"]}==electrodes:
        mode="G0"
    elif {roots["COM"],roots["G1"]}==electrodes:
        mode="G1"
    elif {roots["G0"],roots["G1"]}==electrodes:
        mode="G0_G1_resistor_only"
    else:
        mode="open"
    unclipped = coil_current/p.full_scale_A*p.divisions_per_side
    if abs(unclipped)<1e-10:
        coil_current,unclipped=0.,0.
    command = max(-p.divisions_per_side,min(p.divisions_per_side,unclipped))
    overload = abs(unclipped) > p.divisions_per_side
    # Centre-zero analogue meter: the span fiducial is the two *sides* of the dial.
    # The supplier's terse '% f.s.' marking does not specify the convention used.
    class_bound = None if overload else 2*p.divisions_per_side*p.accuracy_fraction_full_scale
    return dict(electrodes_in_correct_solutions=electrodes_wet, bridge_in_both_solutions=bridge_wet,
                ionic_path_closed=ionic, external_path_closed=external, meter_branch=mode, p115_wiring=p115_wiring,
                qualified_contacts={clip:sorted(nodes) for clip,nodes in qualified.items()},
                jaw_contacts={clip:{k:sorted(v) for k,v in jaws.items()} for clip,jaws in witnesses.items()},
                leads=wiring, emf_reference_V=emf, terminal_voltage_V=voltage,
                bridge_resistance_ohm=p.bridge_resistance_ohm, internal_resistance_ohm=internal,
                cell_current_A=source_current, coil_current_A=coil_current,
                unbounded_divisions=unclipped, commanded_divisions=command,
                overload=overload,
                instrument_accuracy_bound_divisions=class_bound,
                dial_rounding_half_division=.5, physical_cell_uncertainty_A=None,
                physical_cell_calibrated=False)

