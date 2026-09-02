# -*- coding: utf-8 -*-
"""
pv2mpl 绘图端（普通 Python 运行）：
    python pv2mpl_plot.py <out_prefix> [--no-edges] [--fig-w 6.4]

读取 pv2mpl_export.py 生成的 <out_prefix>.npz / .json，用 matplotlib 全矢量重绘：
  - 离散(categorical)与连续(continuous)色标自动识别；
  - 视图方向与 ParaView 相机一致，且保证 +z（深度）朝下（地球物理习惯）；
  - colorbar 高度与绘图区一致；
  - 输出 .pdf / .svg / .png(600dpi)。
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np  # noqa: E402

try:  # Kimi 托管运行时装甲（CJK 字体等）；普通 Python 环境则退回标准 Agg
    sys.path.insert(0, str(Path(sys.executable).parent.parent.parent))
    from daimon_runtime import setup_plot  # noqa: E402
    setup_plot()
except Exception:
    import matplotlib
    matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.collections import LineCollection, PolyCollection  # noqa: E402
from matplotlib.colors import BoundaryNorm, ListedColormap, LogNorm, Normalize  # noqa: E402
from mpl_toolkits.axes_grid1 import make_axes_locatable  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("prefix")
ap.add_argument("--no-edges", action="store_true", help="不画单元边线")
ap.add_argument("--fig-w", type=float, default=6.4, help="图宽（英寸）")
args = ap.parse_args()

data = np.load(args.prefix + ".npz")
info = json.loads(Path(args.prefix + ".json").read_text(encoding="utf-8"))

pts = data["points"]
offsets, pconn = data["poly_offsets"], data["poly_conn"]
tris, tri_cell = data["tris"], data["tri_cell"]
values = data["values"]

# ---- 投影到视图平面（u=右, v=上），方向与 ParaView 一致 ----
right = np.array(info["camera"]["right"])
up = np.array(info["camera"]["up"])
u = pts @ right

# ---- 地球物理约定：+z（深度）朝下且刻度为正值 ----
zhat = np.array([0.0, 0.0, 1.0])
if abs(float(up @ zhat)) > 0.9:   # 视图纵轴就是 z 轴（切片正视图）
    v = pts @ zhat                # v = 实际 z 值
    invert_v = True               # 反转纵轴 -> +z 朝下、标签为正
else:
    v = pts @ up
    invert_v = False

verts = [np.column_stack([u[pconn[o0:o1]], v[pconn[o0:o1]]])
         for o0, o1 in zip(offsets[:-1], offsets[1:])]

# ---- 色标 ----
if info["mode"] == "categorical":
    cat = info["categorical"]
    cat_vals = np.array(cat["values"], dtype=float)
    n_cat = len(cat_vals)
    val_to_idx = {x: i for i, x in enumerate(cat_vals)}
    if info["association"] == "CELLS":
        arr = np.array([val_to_idx[x] for x in values])
    else:
        arr = np.array([val_to_idx[x] for x in values])
    cmap = ListedColormap(cat["colors"][:n_cat])
    norm = BoundaryNorm(np.arange(n_cat + 1) - 0.5, cmap.N)
    cbar_ticks, cbar_labels = np.arange(n_cat), cat["labels"]
else:
    con = info["continuous"]
    cmap = ListedColormap(con["colors"])
    norm = (LogNorm(con["vmin"], con["vmax"]) if con["log"]
            else Normalize(con["vmin"], con["vmax"]))
    arr = values
    cbar_ticks = cbar_labels = None

# ---- SCI 风格 ----
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Nimbus Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 14,
    "axes.linewidth": 0.8,
    "axes.grid": False,
})

# 图高按数据纵横比自适应
u_rng, v_rng = u.max() - u.min(), v.max() - v.min()
fig_w = args.fig_w
fig_h = max(2.0, min(fig_w * v_rng / u_rng * 1.15 + 0.8, 12.0))
fig, ax = plt.subplots(figsize=(fig_w, fig_h))

draw_edges = (not args.no_edges) and ("Edges" in info["representation"]
                                      or info["association"] == "CELLS")
if info["association"] == "CELLS":
    pc = PolyCollection(verts, array=arr, cmap=cmap, norm=norm,
                        edgecolors="k" if draw_edges else "none",
                        linewidths=0.15 if draw_edges else 0)
    ax.add_collection(pc)
    mappable = pc
else:  # POINTS：平滑着色
    import matplotlib.tri as mtri
    triang = mtri.Triangulation(u, v, tris)
    mappable = ax.tripcolor(triang, arr, cmap=cmap, norm=norm, shading="gouraud")
    if draw_edges:
        segs = []
        for o0, o1 in zip(offsets[:-1], offsets[1:]):
            ids = pconn[o0:o1]
            segs += [(ids[i], ids[(i + 1) % len(ids)]) for i in range(len(ids))]
        lc = LineCollection([( (u[a], v[a]), (u[b], v[b]) ) for a, b in segs],
                            colors="k", linewidths=0.15)
        ax.add_collection(lc)

ax.autoscale_view()
ax.set_aspect("equal")
ax.set_facecolor("white")
ax.margins(0)
ax.tick_params(direction="in", top=True, right=True)
if invert_v:
    ax.invert_yaxis()

# 轴标签：按投影轴与实际坐标轴的关系自动命名
def axis_label(vec):
    names = ["X", "Y", "Z"]
    i = int(np.argmax(np.abs(vec)))
    return f"{names[i]} (m)"

ax.set_xlabel(axis_label(right))
ax.set_ylabel(axis_label(up))

# ---- colorbar：高度与绘图区一致 ----
divider = make_axes_locatable(ax)
cax = divider.append_axes("right", size="4.5%", pad=0.08)
if info["mode"] == "categorical":
    cbar = fig.colorbar(mappable, cax=cax, ticks=cbar_ticks,
                        boundaries=np.arange(len(cbar_ticks) + 1) - 0.5)
    cbar.ax.set_yticklabels(cbar_labels)
    # 白色段在白底上需要边框
    cbar.ax.add_patch(plt.Rectangle((0, 0), 1, 1, fill=False, edgecolor="k",
                                    lw=0.8, transform=cbar.ax.transAxes, clip_on=False))
else:
    cbar = fig.colorbar(mappable, cax=cax)
cbar.ax.tick_params(direction="out", length=3)
cbar.set_label(info["colorbar_title"])

fig.savefig(args.prefix + "_mpl.pdf", bbox_inches="tight")
fig.savefig(args.prefix + "_mpl.svg", bbox_inches="tight")
fig.savefig(args.prefix + "_mpl.png", dpi=600, bbox_inches="tight")
print("done:", args.prefix + "_mpl.pdf/svg/png")
print("mode:", info["mode"], "| invert_v:", invert_v,
      "| data range:", float(values.min()), "-", float(values.max()))
