"""Update the calibrated flame and cobalt-glass render appearance."""

import math

import numpy as np
from pxr import Gf, UsdGeom, UsdShade


class Visuals:
    def __init__(self,stage,lamp,wire,wick):
        self.wick = np.asarray(wick)
        path = lamp+"/Flame"
        self.flame_scale = stage.GetPrimAtPath(path).GetAttribute("xformOp:scale")
        self.plume_move = stage.GetPrimAtPath(path+"/LineEmission").GetAttribute("xformOp:translate")
        self.parts = []
        for name in ("OuterTint","InnerTint"):
            base = path+"/LineEmission/"+name
            shape = UsdGeom.Imageable(stage.GetPrimAtPath(base))
            material = UsdShade.Shader.Get(stage,base+"Mat/Preview")
            self.parts.append((shape,material.GetInput("emissiveColor")))
        self.film = UsdGeom.Imageable(stage.GetPrimAtPath(wire+"/LiquidFilm"))
        self.active = False
        self.sodium = self.potassium = 0.
        self.flicker = 1.
        self.wet = False

    def update(self, observation, sample, t):
        # The same material state drives all observation paths. An optical
        # render pass applies the narrow-band attenuation when a beam crosses
        # the modeled cobalt glass.
        na,k = sample["na_emission"],sample["k_emission"]
        path_active = (na+k)>.004
        flicker = 1 + .018*math.sin(34*t) + .009*math.sin(57*t)
        self.flame_scale.Set(Gf.Vec3f(1.,1.,flicker))
        wet = sample["water_film"]>.22
        if wet != self.wet:
            (self.film.MakeVisible if wet else self.film.MakeInvisible)()
            self.wet = wet
        if path_active != self.active:
            for shape,_ in self.parts:
                (shape.MakeVisible if path_active else shape.MakeInvisible)()
            self.active = path_active
        if path_active:
            pos = np.array(observation["tip_m"])-self.wick
            self.plume_move.Set(Gf.Vec3d(.53*pos[0],.53*pos[1],min(pos[2]+.001,.030)))
            self.sodium,self.potassium,self.flicker = na,k,flicker
            self.set_sodium_transmission(1.)

    def set_sodium_transmission(self, transmission):
        # Sodium D radiation is one narrow spectral band. Its sRGB red
        # component is not red light that can pass through cobalt glass.
        sodium = transmission * self.sodium * np.array([6.8,3.9,.020])
        potassium = self.potassium * np.array([1.08,1.03,1.35])
        rgb = self.flicker * (sodium + potassium)
        visible = self.sodium * transmission + self.potassium > .004
        for index,(shape,emission) in enumerate(self.parts):
            # A rejected line contributes neither visible radiance nor an
            # opaque silhouette. The baseline ethanol flame stays present.
            target_visibility = UsdGeom.Tokens.inherited if visible else UsdGeom.Tokens.invisible
            visibility = shape.GetVisibilityAttr()
            if visibility.Get() != target_visibility:
                visibility.Set(target_visibility)
            emission.Set(Gf.Vec3f(*(rgb*(.72+.38*index))))
