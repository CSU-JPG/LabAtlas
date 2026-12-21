"""Renderer settings for the frozen lab."""
import carb

def apply_render_settings(cfg):
    s = carb.settings.get_settings()
    bounces = int(cfg["video"]["max_bounces"])
    ghost = float(cfg["video"].get("invisible_light_ghost_factor", 0.75))
    refraction_ghost = float(cfg["video"].get("invisible_light_refraction_ghost_factor", ghost))
    exp = cfg["environment"]["exposure"]

    s.set("/rtx/rendermode", "RealTimePathTracing")
    s.set("/rtx/rtpt/maxBounces", bounces)
    s.set("/rtx/rtpt/maxSpecularAndTransmissionBounces", bounces)
    s.set("/rtx/raytracing/invisLightReflectionsGhostFactor", ghost)
    s.set("/rtx/raytracing/invisLightRefractionsGhostFactor", refraction_ghost)
    s.set("/rtx/rtpt/translucency/virtualMotion/enabled", True)
    s.set("/rtx/post/tonemap/op", 4)
    s.set("/rtx/post/tonemap/enableAutoExposure", False)
    s.set("/rtx/post/tonemap/filmIso", float(exp["iso"]))
    s.set("/rtx/post/tonemap/fNumber", float(exp["f_stop"]))
    s.set("/rtx/post/colorcorr/contrast", [float(exp["color_contrast"])] * 3)
    s.set("/rtx/post/colorcorr/saturation", [float(exp["color_saturation"])] * 3)
    s.set("/rtx/post/dlss/execMode", 2)
    s.set("/rtx/post/aa/op", 4)
    s.set("/rtx-transient/dlssg/enabled", False)
    s.set("/rtx/post/motionblur/enabled", False)
    s.set("/rtx/post/bloom/enabled", True)
    s.set("/rtx/post/bloom/threshold", 1.85)
    s.set("/rtx/post/bloom/intensity", 0.14)

    # Read back mandatory RT2 bounce limits
    assert s.get("/rtx/rendermode") == "RealTimePathTracing"
    assert s.get("/rtx/rtpt/maxBounces") == bounces
    assert s.get("/rtx/rtpt/maxSpecularAndTransmissionBounces") == bounces
    assert s.get("/rtx/raytracing/invisLightRefractionsGhostFactor") == refraction_ghost
    return {
        "renderer": "RealTimePathTracing",
        "max_bounces": bounces,
        "max_specular_transmission_bounces": bounces,
        "invisible_light_refraction_ghost_factor": refraction_ghost,
        "film_iso": float(exp["iso"]),
        "f_stop": float(exp["f_stop"]),
    }
