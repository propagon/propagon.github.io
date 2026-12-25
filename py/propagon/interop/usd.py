"""OpenUSD scenes in and out (3.2): the scene format of NVIDIA Omniverse and the
Aerial Omniverse Digital Twin. Needs ``usd-core`` (``pip install 'propagon[interop]'``)."""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from .base import need


def _faces(counts, indices, left_handed, pts):
    """Triangles of a USD mesh's polygons."""
    from ..scene import polygon_faces
    out, o = [], 0
    for n in counts:
        idx = np.asarray(indices[o:o + n], int)
        o += n
        if n == 3:
            tri = [(0, 1, 2)]
        elif n > 3:
            tri = polygon_faces(pts[idx], range(len(idx)))
        else:
            continue
        for t in tri:
            t = idx[list(t)]
            out.append(t[::-1] if left_handed else t)
    return np.array(out, int).reshape(-1, 3)


def load_usd(path, ground: str = "auto", objects=None, default_material="itu-concrete", material_of=None, origin=None):
    """A :class:`~propagon.scene.Scene` from a ``.usd``, ``.usda``, ``.usdc`` or
    ``.usdz`` stage, in metres with z up (the stage's ``metersPerUnit`` and
    ``upAxis`` are applied).

    Every visible mesh becomes a shape. Its material is ``material_of(prim
    path)`` if given and not ``None``; otherwise the name of the bound material is
    matched as in :func:`propagon.load_scene`. ``ground``, ``objects`` and
    ``origin`` also work as there; ``scene.import_report["unmatched"]`` lists
    material names that fell back to ``default_material``."""
    from ..materials import get_material
    from ..sceneio import _build, material_for
    need("pxr")
    from pxr import Usd, UsdGeom, UsdShade
    stage = Usd.Stage.Open(str(path))
    unit = UsdGeom.GetStageMetersPerUnit(stage)
    y_up = UsdGeom.GetStageUpAxis(stage) == UsdGeom.Tokens.y
    cache = UsdGeom.XformCache()
    report = dict(unmatched=[], skipped=[])
    shapes = []
    for prim in stage.Traverse(Usd.TraverseInstanceProxies()):
        if not prim.IsA(UsdGeom.Mesh):
            continue
        g = UsdGeom.Mesh(prim)
        if g.ComputeVisibility() == UsdGeom.Tokens.invisible:
            report["skipped"].append(f"{prim.GetPath()} (invisible)")
            continue
        pts = np.array(g.GetPointsAttr().Get() or [], float).reshape(-1, 3)
        counts, idx = g.GetFaceVertexCountsAttr().Get(), g.GetFaceVertexIndicesAttr().Get()
        if not len(pts) or not counts:
            report["skipped"].append(f"{prim.GetPath()} (empty)")
            continue
        M = np.array(cache.GetLocalToWorldTransform(prim))         # row vectors
        v = pts @ M[:3, :3] + M[3, :3]
        if y_up:
            v = np.stack([v[:, 0], -v[:, 2], v[:, 1]], 1)
        left = (g.GetOrientationAttr().Get() == UsdGeom.Tokens.leftHanded) != (np.linalg.det(M[:3, :3]) < 0)
        m = material_of(str(prim.GetPath())) if material_of else None
        if m is None:
            bound = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()[0]
            label = bound.GetPrim().GetName() if bound else prim.GetName()
            m = material_for(label)
            if m is None:
                if label not in report["unmatched"]:
                    report["unmatched"].append(label)
                m = default_material
        shapes.append(dict(name=str(prim.GetPath()).strip("/").replace("/", "."), vertices=v * unit,
                           faces=_faces(counts, idx, left, v), material=get_material(m)))
    if not shapes:
        raise ValueError(f"no meshes in {path}")
    return _build(shapes, ground, objects, origin, report, "itu-medium-dry-ground")


def save_usd(scene, path, ground_size="auto") -> Path:
    """Write a scene as an OpenUSD stage (z up, centimetres as Omniverse uses by
    default): one mesh per shape under ``/World`` and one named material per
    Propagon material under ``/World/Looks``."""
    from ..sceneio import _color, scene_meshes
    need("pxr")
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade, Vt
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.unlink(missing_ok=True)
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageMetersPerUnit(stage, 0.01)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/World").GetPrim())

    def ident(s):
        s = re.sub(r"\W+", "_", s, flags=re.ASCII)
        return "_" + s if not s or s[0].isdigit() else s
    mats, used = {}, set()
    for m in scene_meshes(scene, ground_size if getattr(scene, "ground_plane", True) else None):
        mat = m["material"]
        if mat.name not in mats:
            p = f"/World/Looks/{ident(mat.name)}"
            sm = UsdShade.Material.Define(stage, p)
            sh = UsdShade.Shader.Define(stage, p + "/Shader")
            sh.CreateIdAttr("UsdPreviewSurface")
            rgb = [float(c) for c in list(_color(mat, m["kind"]))[:3]]
            sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*rgb))
            sm.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
            mats[mat.name] = sm
        name = base = ident(m["slug"])
        k = 2
        while name in used:
            name, k = f"{base}_{k}", k + 1
        used.add(name)
        g = UsdGeom.Mesh.Define(stage, f"/World/{name}")
        f = np.asarray(m["faces"], np.int32)
        g.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.asarray(m["vertices"] * 100.0, np.float32)))
        g.CreateFaceVertexCountsAttr(Vt.IntArray([3] * len(f)))
        g.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(f.ravel()))
        g.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
        UsdShade.MaterialBindingAPI.Apply(g.GetPrim()).Bind(mats[mat.name])
    stage.GetRootLayer().Save()
    return path
