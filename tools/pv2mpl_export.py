# -*- coding: utf-8 -*-
"""
pv2mpl 导出端（用 pvpython 运行）：
    & "c:\\Program Files\\ParaView 6.0.1\\bin\\pvpython.exe" pv2mpl_export.py <state.py|state.pvsm> <out_prefix>

工作流：
  1. 在 ParaView GUI 里手动调好切片、着色数组、colorbar（范围/对数/预设色标都可）；
  2. File -> Save State... -> 保存为 Python state (*.py)（推荐，可读可改；.pvsm 也支持）；
  3. 用本脚本加载状态文件，自动找到“可见且带颜色查找表”的表示（即切片），
     导出几何 + 标量 + LUT 采样 + 相机基矢量 -> <out_prefix>.npz / <out_prefix>.json
"""
import json
import sys

import numpy as np
import paraview
import paraview.simple as pvs
from paraview import servermanager
from vtkmodules.util.numpy_support import vtk_to_numpy

# 防止状态文件里的 Interact() 阻塞批处理
pvs.Interact = lambda *a, **k: None

# ---------------------------------------------------------------- 参数
if len(sys.argv) < 3:
    print("usage: pvpython pv2mpl_export.py <state.py|state.pvsm> <out_prefix>")
    sys.exit(1)
STATE, OUT = sys.argv[1], sys.argv[2]

# ---------------------------------------------------------------- 加载状态
if STATE.lower().endswith(".pvsm"):
    pvs.LoadState(STATE)
else:
    with open(STATE, "r", encoding="utf-8") as f:
        code = compile(f.read(), STATE, "exec")
    exec(code, {"__name__": "__main__"})

# ---------------------------------------------------------------- 找到目标表示（可见 + 有 LUT）
target_view, target_rep = None, None
for view in pvs.GetRenderViews():
    for rep in view.Representations:
        try:
            if not rep.Visibility:
                continue
            arr = rep.ColorArrayName  # ['CELLS'|'POINTS'|..., name]
            if rep.LookupTable is not None and arr and arr[1]:
                target_view, target_rep = view, rep   # 取最后一个（切片通常后建）
        except Exception:
            continue
if target_rep is None:
    raise RuntimeError("没有找到可见且按数组着色的表示，请检查状态文件。")

lut = target_rep.LookupTable
assoc, arr_name = target_rep.ColorArrayName[0], target_rep.ColorArrayName[1]
rep_type = str(target_rep.Representation)
print(f"view={target_view.SMProxy.GetGlobalID()} array=({assoc},{arr_name}) rep={rep_type}")

# ---------------------------------------------------------------- 取数据（兼容复合数据集）
dset = servermanager.Fetch(target_rep.Input)

def to_polydata(ds):
    if hasattr(ds, "GetPolys"):
        return ds
    from vtkmodules.vtkFiltersCore import vtkAppendPolyData
    app = vtkAppendPolyData()
    leaves = []
    def collect(d):
        if d is None:
            return
        if hasattr(d, "GetPolys"):
            leaves.append(d)
        elif hasattr(d, "GetNumberOfBlocks"):
            for i in range(d.GetNumberOfBlocks()):
                collect(d.GetBlock(i))
        elif hasattr(d, "GetNumberOfPartitions"):
            for i in range(d.GetNumberOfPartitions()):
                collect(d.GetPartition(i))
    collect(ds)
    if not leaves:
        raise RuntimeError("Fetch 结果中没有多边形数据（不是切片？）")
    for lf in leaves:
        app.AddInputData(lf)
    app.Update()
    return app.GetOutput()

poly = to_polydata(dset)
print("cells:", poly.GetNumberOfCells(), "points:", poly.GetNumberOfPoints())

pts = vtk_to_numpy(poly.GetPoints().GetData()).astype(np.float64)
offsets = vtk_to_numpy(poly.GetPolys().GetOffsetsArray()).astype(np.int64)
pconn = vtk_to_numpy(poly.GetPolys().GetConnectivityArray()).astype(np.int64)

if assoc == "CELLS":
    arr_vtk = poly.GetCellData().GetArray(arr_name)
    if arr_vtk is None:      # 容错：数据实际在点上
        arr_vtk = poly.GetPointData().GetArray(arr_name)
        assoc = "POINTS"
elif assoc == "POINTS":
    arr_vtk = poly.GetPointData().GetArray(arr_name)
    if arr_vtk is None:
        arr_vtk = poly.GetCellData().GetArray(arr_name)
        assoc = "CELLS"
else:
    raise RuntimeError(f"暂不支持 {assoc} 关联的数组")
if arr_vtk is None:
    raise RuntimeError(f"切片数据中找不到数组 {arr_name}")
values = vtk_to_numpy(arr_vtk).astype(np.float64)

# 扇形三角化（点数据平滑着色用；单元数据也能用）
tris_list, tri_cell = [], []
for cid in range(len(offsets) - 1):
    ids = pconn[offsets[cid]:offsets[cid + 1]]
    for k in range(1, len(ids) - 1):
        tris_list.append((ids[0], ids[k], ids[k + 1]))
        tri_cell.append(cid)
tris = np.asarray(tris_list, dtype=np.int64)
tri_cell = np.asarray(tri_cell, dtype=np.int64)

# ---------------------------------------------------------------- LUT -> JSON
COLORSPACE_MAP = {"RGB": 0, "HSV": 1, "Lab": 2, "Diverging": 3,
                  "Lab/CIEDE2000": 4, "Step": 5}

def sample_continuous_lut(lut, n=256):
    """用与 ParaView 相同的 vtkColorTransferFunction 语义采样 n 个颜色。"""
    try:
        from vtkmodules.vtkRenderingColor import vtkDiscretizableColorTransferFunction as TF
    except ImportError:
        from vtkmodules.vtkRenderingCore import vtkColorTransferFunction as TF
    rp = list(lut.RGBPoints)                    # [v,r,g,b, ...]
    vals = rp[0::4]
    vmin, vmax = float(vals[0]), float(vals[-1])
    use_log = bool(getattr(lut, "UseLogScale", 0))
    if use_log and vmin <= 0:
        print(f"WARN: 对数色标要求 vmin>0，当前 vmin={vmin}，已退回线性")
        use_log = False
    cs_raw = lut.ColorSpace
    cs_name = (cs_raw if isinstance(cs_raw, str) else str(cs_raw)).strip("'\"")
    cs = COLORSPACE_MAP.get(cs_name, None)
    if cs is None:                       # 兜底：尝试整数
        try:
            cs = int(cs_raw)
        except Exception:
            print("WARN: 未识别的 ColorSpace:", cs_name, "按 RGB 处理")
            cs = 0
    print("ColorSpace:", cs_name, "->", cs)

    tf = TF()
    for setter, val in [(0, tf.SetColorSpaceToRGB), (1, tf.SetColorSpaceToHSV),
                        (2, tf.SetColorSpaceToLab), (3, tf.SetColorSpaceToDiverging)]:
        if cs == setter:
            val()
    if cs == 1 and hasattr(tf, "HSVWrapOff"):
        tf.HSVWrapOff()
    for i in range(len(vals)):
        tf.AddRGBPoint(vals[i], rp[4 * i + 1], rp[4 * i + 2], rp[4 * i + 3])
    if hasattr(tf, "SetNumberOfValues") and getattr(lut, "Discretize", 0):
        tf.DiscretizeOn()
        tf.SetNumberOfValues(int(lut.NumberOfTableValues))
    if use_log:
        tf.SetScaleToLog10()

    if use_log and vmin > 0:
        xs = np.logspace(np.log10(vmin), np.log10(vmax), n)
    else:
        xs = np.linspace(vmin, vmax, n)
    rgb = np.array([tf.GetColor(float(x)) for x in xs])
    return {"vmin": vmin, "vmax": vmax, "log": use_log, "colors": rgb.tolist()}

# colorbar 标题：先在视图里找绑定该 LUT 的 scalar bar，读不到再退回数组名
bar_title = None
for view in pvs.GetRenderViews():
    for rep in view.Representations:
        try:
            if (hasattr(rep, "Title") and hasattr(rep, "LookupTable")
                    and rep.LookupTable is lut):
                t = rep.Title
                t = t if isinstance(t, str) else str(list(t)[0])
                t = t.strip().strip("'\"")
                if t:
                    bar_title = t
        except Exception:
            continue
if not bar_title:
    bar_title = arr_name

info = {
    "array_name": arr_name,
    "association": assoc,                 # CELLS / POINTS
    "representation": rep_type,           # Surface / Surface With Edges / ...
    "colorbar_title": bar_title,
}
if getattr(lut, "InterpretValuesAsCategories", 0):
    ann = list(lut.Annotations)           # [value, name, ...]
    info["mode"] = "categorical"
    info["categorical"] = {
        "values": [float(ann[i]) for i in range(0, len(ann), 2)],
        "labels": [ann[i + 1] for i in range(0, len(ann), 2)],
        "colors": np.array(list(lut.IndexedColors), dtype=float).reshape(-1, 3).tolist(),
    }
else:
    info["mode"] = "continuous"
    info["continuous"] = sample_continuous_lut(lut)

# 相机基矢量（把 3D 投到视图平面；绘图端据此保证方向与 ParaView 一致）
pos = np.array(target_view.CameraPosition, dtype=float)
foc = np.array(target_view.CameraFocalPoint, dtype=float)
up = np.array(target_view.CameraViewUp, dtype=float)
fwd = foc - pos
fwd /= np.linalg.norm(fwd)
right = np.cross(fwd, up)
right /= np.linalg.norm(right)
true_up = np.cross(right, fwd)
info["camera"] = {"right": right.tolist(), "up": true_up.tolist(), "forward": fwd.tolist()}

with open(OUT + ".json", "w", encoding="utf-8") as f:
    json.dump(info, f, indent=2, ensure_ascii=False)
np.savez_compressed(OUT + ".npz", points=pts, poly_offsets=offsets, poly_conn=pconn,
                    tris=tris, tri_cell=tri_cell, values=values)
print("saved:", OUT + ".npz /", OUT + ".json")
print("mode:", info["mode"], "| title:", bar_title)
