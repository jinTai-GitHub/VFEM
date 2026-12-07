# VFEM — 矢量有限元三维电磁正演与反演

**基于八叉树网格与棱边（矢量）基函数的频率域三维电磁正演 + 反演框架。**
C++ 实现，耦合 MUMPS 稀疏直接求解器与 MPI 并行，用 Smolyak / Sherman–Morrison–Woodbury
低秩修正加速反演中的大规模线性求解。

> **已归档。** 本项目是作者 2024–2025 年的主力代码，**后续已整体迁移并重写为
> [octreeEM](https://github.com/jinTai-GitHub/octreeEM)**。此仓库保留的是当年那一版实现，
> 用于记录方法演进与具体实现细节，**不再维护**。
>
> 与 [regular-grid-fem](https://github.com/jinTai-GitHub/regular-grid-fem) 的区别：
> 本项目用**八叉树（非结构）网格**，那一个用**规则网格**。

## 内容概览

| 模块 | 文件 | 作用 |
|---|---|---|
| 八叉树 | `src/Octree.cpp/.h`、`OctreeSupport.h` | 网格剖分、邻域检索、Morton 编码 |
| 矢量有限元 | `src/VFEM.cpp/.h`、`OctreeVFEM.cpp/.h` | 六面体棱边矢量基函数、伽辽金离散 |
| MPI 并行 | `src/OctreeVFEMmpi.cpp/.h`、`OctreeVFEMmpi_auto.cpp` | 域分解组装与求解 |
| 线性求解 | `src/MUMPSpp.h`、`src/include/libSolverMUMPS/` | MUMPS 稀疏直接法封装 |
| 低秩加速 | `src/SMWpp.h`、`ShermanMorrisonWoodury.hpp` | 反演中 Hessian 的低秩修正求解 |
| 优化 | `src/LBFGS.hpp`、`LinearSearch.hpp`、`inversion.hpp` | L-BFGS / 线搜索 / 反演主循环 |
| 物理与源 | `src/PhysicsFDEM.h`、`ElecMagField.h`、`Source.h`、`greenFuncField.h`、`greenTensor.h` | 频率域电磁场、Green 函数、源 |
| 地形 | `src/TerrainFMM.h` | 地形与快速行进 |
| 互操作 | `src/jsonVFEM.h`、`eigenJson.h`、`matrix_io.hpp`、`timeFreqTrans.py` | JSON 配置、矩阵 IO、时频转换 |
| 算例 | `tests/` | AEM / WFEM 有效性验证与反演算例 |

## 文档

仓库根目录的 Markdown 是当时的设计与查阅笔记，比 README 更详细：

- `FE-IE正演加速.md` — 有限元–积分方程混合与加速思路
- `八叉树.md` — 八叉树剖分与编码
- `反演方法.md`、`三维反演查阅资料.md` — 反演方法调研
- `雅可比矩阵加速计算策略.md` — 雅可比计算与压缩
- `时频转换.md` — 时频转换实现
- `windows MUMPS 环境.md` — Windows 下 MUMPS 环境配置

## 构建说明

⚠️ **仓库不包含第三方库。** 为保持体积与许可证清晰，以下依赖已从源码树中移除，
需要自行获取并放到 `src/include/`（或改用系统安装 + CMake 查找）：

| 依赖 | 用途 | 许可证 |
|---|---|---|
| [Eigen 3](https://eigen.tuxfamily.org/) | 稠密/稀疏线性代数 | MPL2 |
| [nlohmann/json](https://github.com/nlohmann/json) | JSON 配置 | MIT |
| [LBFGSpp](https://github.com/yixuan/LBFGSpp) | L-BFGS 优化 | MIT |
| [libmorton](https://github.com/Forceflow/libmorton) | Morton 编码 | MIT |
| [csrch](https://github.com/aliong/csrch) | 线搜索回溯 | — |
| MUMPS | 稀疏直接求解 | CeCILL-C |

本仓库**自己写的那部分**（`src/include/libSolverMUMPS/`、`greenTensor/`、`ElecMagField/`）
是保留的。

构建入口见 `tests/CMakeLists.txt`；当年在 WSL / Linux + gcc 下开发。

## 关于原作者保留的代码

`src/include/libSolverMUMPS/` 里带 `c_example.cpp`、`test*.cpp`、`fort.1` 等，
是当时对接 MUMPS 的试验残留，为保留历史原样未删。

## License

MIT，见 [LICENSE](LICENSE)。第三方库按其各自许可证使用。
