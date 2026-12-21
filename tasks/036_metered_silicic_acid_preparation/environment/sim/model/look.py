def apply_look_properties(stage, filename):
    """Apply visual opinions without resyncing every live USD physics prim."""
    from pxr import Sdf, UsdUtils

    source = Sdf.Layer.FindOrOpen(str(filename))
    authoring = Sdf.Layer.CreateAnonymous("approved-look.usda")
    authoring.TransferContent(source)
    UsdUtils.ModifyAssetPaths(
        authoring, lambda asset: Sdf.ComputeAssetPathRelativeToLayer(source, asset))
    layer = stage.GetSessionLayer()
    changes = []

    def read(spec):
        path = spec.path
        if not stage.GetPrimAtPath(path):
            changes.append((spec, True))
            return
        if spec.properties or "apiSchemas" in spec.ListInfoKeys():
            changes.append((spec, False))
        for child in spec.nameChildren:
            read(child)

    for root in authoring.rootPrims:
        read(root)
    with Sdf.ChangeBlock():
        for spec, new_prim in changes:
            if new_prim:
                Sdf.CreatePrimInLayer(layer, spec.path.GetParentPath())
                Sdf.CopySpec(authoring, spec.path, layer, spec.path)
                continue
            override = Sdf.CreatePrimInLayer(layer, spec.path)
            if "apiSchemas" in spec.ListInfoKeys():
                override.SetInfo("apiSchemas", spec.GetInfo("apiSchemas"))
            for prop in spec.properties:
                Sdf.CopySpec(authoring, prop.path, layer, prop.path)

