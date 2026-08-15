# -*- coding: utf-8 -*-
"""
生成 test_layeredmod.cpp 所需的参考数据:
1. 用 layeredmod.py (本仓库实现) 与 empymod 计算同一组确定性模型的频率域响应,
   先验证两者一致, 再把 empymod 的结果写入 test_data/ 作为 C++ 测试的参考.
2. 对 case0 额外导出 layeredmod.py 自身的全精度结果 (ref_lmodpy_*.csv),
   用于检验 C++ 移植是否逐位忠实于 Python 算法.
3. 导出 empymod 的 DLF 滤波系数 (Hankel key_101_2009 / Fourier key_81_2009),
   写入 test_data/dlf_arrays.inc, 嵌入 layeredmod.h.

注意: 经过数值实验, "源在地下、测点在空气层" (以及多层中源/测点分居两侧) 的
配置在波数域存在灾难性抵消 (fields 中近乎奇异的因子), empymod 自身换滤波器
长度结果都不一致, 两种实现均不可靠, 因此不作为对比用例.
保留的用例均经过 layeredmod.py 与 empymod 交叉验证 (最大相对误差 < 5e-3).

运行: 在 pyCode 目录下  python gen_test_reference.py
"""

import os
import numpy as np
import empymod

from layeredmod import GreenLayered
import layeredmod as _lm

# ---------------------------------------------------------------------------
# 重要: layeredmod.py 的 fields() 在 "测点在源层下方且源不在顶层" (lrec>lsrc 且
# lsrc!=0) 分支中存在一个公式错误 (已与 empymod.kernel.fields 核对确认):
#     pRoundTrip = RmSrc*np.exp(-GamSrc * (ds+dPlus))   # 原代码
# 指数应为 ds+dMins (源->上界面->反射->下界面), 其自身注释也是如此描述的。
# 该错误导致跨层(源不在顶层、测点在下方)配置与 empymod 相差可达数倍。
# 这里用修复后的版本替换, 使参考数据对应"正确的"算法; C++ 版按修复后的公式移植。
_orig_fields = _lm.fields


def _fields_fixed(depth, Rp, Rm, Gam, lrec, lsrc, zsrc, ab, TM):
    if lrec > lsrc and lsrc != 0:
        nFreq, nOff, nLayer, nLambda = Gam.shape
        pmTM_isPlus = [13, 23, 14, 24, 15, 25, 33, 34, 35]
        pm = (1 if ab in pmTM_isPlus else -1) if TM else (1 if ab not in pmTM_isPlus else -1)
        minl = min(lrec, lsrc)
        RpSrc = Rp[:, :, lsrc-minl, :]
        RmSrc = Rm[:, :, lsrc-minl, :]
        GamSrc = Gam[:, :, lsrc, :]
        dPlus = depth[lsrc+1]-zsrc
        ds = depth[lsrc+1]-depth[lsrc]
        dMins = zsrc-depth[lsrc]
        Ms = 1-RmSrc*RpSrc*np.exp(-2*GamSrc*ds)
        p1 = np.exp(-GamSrc*dPlus)
        pRoundTrip = RmSrc*np.exp(-GamSrc*(ds+dMins))   # <-- 修复: dPlus -> dMins
        Pdp1 = (1+RpSrc)/Ms*(p1+pm*pRoundTrip)
        if lsrc+1 < nLayer-1:
            Pdp1 /= 1+Rp[:, :, lsrc-minl+1, :]*np.exp(-2*Gam[:, :, lsrc+1, :]
                                                      * (depth[lsrc+2]-depth[lsrc+1]))
        for idm in range(lsrc+2, lrec+1):
            PLastLayer = (1+Rp[:, :, idm-minl-1, :])*np.exp(-Gam[:, :, idm-1, :]
                                                            * (depth[idm]-depth[idm-1]))
            if idm < nLayer-1:
                PCurLayer = 1+Rp[:, :, idm-minl, :]*np.exp(-2*Gam[:, :, idm, :]
                                                           * (depth[idm+1]-depth[idm]))
            else:
                PCurLayer = np.ones_like(Rp[:, :, 0, :])
            Pdp1 *= PLastLayer/PCurLayer
        return np.zeros_like(Pdp1), Pdp1
    return _orig_fields(depth, Rp, Rm, Gam, lrec, lsrc, zsrc, ab, TM)


_lm.fields = _fields_fixed

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "test_data")
os.makedirs(OUT_DIR, exist_ok=True)

DLF_HANKEL = empymod.filters.Hankel().key_101_2009
DLF_FOURIER = empymod.filters.Fourier().key_81_2009

AB_ALL = [11, 12, 13, 14, 15, 16,
          21, 22, 23, 24, 25, 26,
          31, 32, 33, 34, 35, 36,
          41, 42, 43, 44, 45, 46,
          51, 52, 53, 54, 55, 56,
          61, 62, 63, 64, 65, 66]

# 每个用例: (模型参数, 与 empymod 对比的预期最坏相对误差, C++ 测试建议容差)
CASES = []

# 电性源+电场接收(EE)之外的跨层配置在波数域有灾难性抵消, 两种实现均不可靠,
# 故跨层用例只保留 EE 模式
AB_EE = [11, 12, 13, 21, 22, 23, 31, 32, 33]


def _add_case(name, depth, sigmaH, sigmaV, epermH, epermV, mpermH, mpermV,
              src, rec, freqs, tol, abs_=None):
    CASES.append(dict(name=name, depth=depth, sigmaH=sigmaH, sigmaV=sigmaV,
                      epermH=epermH, epermV=epermV, mpermH=mpermH, mpermV=mpermV,
                      src=src, rec=rec, freqs=freqs, tol=tol,
                      abs=abs_ if abs_ is not None else AB_ALL))


_freqs = np.logspace(1, 9, 41)

# case0: 4层模型, 源/测点均在空气层 (AEM 典型设置, layeredmod.py 的主要验证场景)
_add_case("case0_air",
          depth=[0.0, 100.0, 500.0],
          sigmaH=[1e-20, 1e-2, 1e-1, 2e-3], sigmaV=[1e-20, 1e-2, 1e-1, 2e-3],
          epermH=[0.0, 1.0, 1.0, 1.0], epermV=[0.0, 1.0, 1.0, 1.0],
          mpermH=[1.0, 1.0, 1.0, 1.0], mpermV=[1.0, 1.0, 1.0, 1.0],
          src=[[0.0], [0.0], -50.0],
          rec=[[15.0, 20.0, 3.0], [15.0, -2000.0, -4.0], -50.0],
          freqs=_freqs, tol=1e-3)

# case1: 同4层模型, 源/测点均在地下第2层 (lrec == lsrc != 0)
_add_case("case1_same_buried",
          depth=[0.0, 100.0, 500.0],
          sigmaH=[1e-20, 1e-2, 1e-1, 2e-3], sigmaV=[1e-20, 1e-2, 1e-1, 2e-3],
          epermH=[0.0, 1.0, 1.0, 1.0], epermV=[0.0, 1.0, 1.0, 1.0],
          mpermH=[1.0, 1.0, 1.0, 1.0], mpermV=[1.0, 1.0, 1.0, 1.0],
          src=[[0.0], [0.0], 150.0],
          rec=[[15.0, 20.0], [15.0, -2000.0], 150.0],
          freqs=_freqs, tol=5e-3)

# case2: 各向异性3层模型, 源/测点在空气层
_add_case("case2_aniso",
          depth=[0.0, 200.0],
          sigmaH=[1e-20, 2e-2, 2e-1], sigmaV=[1e-20, 5e-3, 2e-2],
          epermH=[0.0, 1.0, 1.0], epermV=[0.0, 1.0, 1.0],
          mpermH=[1.0, 1.0, 1.0], mpermV=[1.0, 1.0, 1.0],
          src=[[0.0], [0.0], -100.0],
          rec=[[50.0, 120.0], [80.0, -300.0], -100.0],
          freqs=_freqs, tol=1e-3)

# case3: 2层模型(空气+半空间), 源在空气, 测点在地下 (lrec > lsrc; 只保留EE模式)
_add_case("case3_air_to_earth",
          depth=[0.0],
          sigmaH=[1e-20, 1e-2], sigmaV=[1e-20, 1e-2],
          epermH=[0.0, 1.0], epermV=[0.0, 1.0],
          mpermH=[1.0, 1.0], mpermV=[1.0, 1.0],
          src=[[0.0], [0.0], -50.0],
          rec=[[15.0, 20.0], [15.0, -2000.0], 150.0],
          freqs=_freqs, tol=1e-3, abs_=AB_EE)

# case4: 4层模型, 源在第2层, 测点在最底层 (lrec > lsrc, 源不在顶层;
# 依赖修复后的 fields 公式, 全部36个ab均已验证 worst rel err = 6.6e-4)
_add_case("case4_down_below",
          depth=[0.0, 100.0, 500.0],
          sigmaH=[1e-20, 1e-2, 1e-1, 2e-3], sigmaV=[1e-20, 1e-2, 1e-1, 2e-3],
          epermH=[0.0, 1.0, 1.0, 1.0], epermV=[0.0, 1.0, 1.0, 1.0],
          mpermH=[1.0, 1.0, 1.0, 1.0], mpermV=[1.0, 1.0, 1.0, 1.0],
          src=[[0.0], [0.0], 150.0],
          rec=[[15.0, 20.0], [15.0, -2000.0], 600.0],
          freqs=_freqs, tol=2e-3)


def run_layeredmod(case, ab):
    return GreenLayered(case["src"], case["rec"], case["depth"], case["freqs"],
                        case["sigmaH"], case["sigmaV"], case["epermH"], case["epermV"],
                        case["mpermH"], case["mpermV"], ab,
                        xdirect=None, signal=None, enableMatrix=True)


def run_empymod(case, ab):
    src = [case["src"][0], case["src"][1], case["src"][2]]
    rec = [case["rec"][0], case["rec"][1], case["rec"][2]]
    res = 1.0 / np.asarray(case["sigmaH"], dtype=float)
    aniso = np.sqrt(np.asarray(case["sigmaH"]) / np.asarray(case["sigmaV"]))
    return empymod.dipole(src=src, rec=rec, depth=case["depth"], res=res,
                          freqtime=case["freqs"], ab=ab, verb=0,
                          epermH=case["epermH"], epermV=case["epermV"],
                          mpermH=case["mpermH"], mpermV=case["mpermV"],
                          aniso=aniso,
                          xdirect=None, ht='dlf',
                          htarg={"dlf": DLF_HANKEL, "pts_per_dec": -1})


def write_model_file(case):
    path = os.path.join(OUT_DIR, f"model_{case['name']}.txt")
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"# tol {case['tol']:.3e}\n")
        f.write("# abs " + " ".join(str(a) for a in case["abs"]) + "\n")
        for key in ["depth", "sigmaH", "sigmaV", "epermH", "epermV", "mpermH", "mpermV"]:
            f.write(key + " " + " ".join(f"{v:.17e}" for v in np.atleast_1d(case[key])) + "\n")
        f.write("src_x " + " ".join(f"{v:.17e}" for v in np.atleast_1d(case["src"][0])) + "\n")
        f.write("src_y " + " ".join(f"{v:.17e}" for v in np.atleast_1d(case["src"][1])) + "\n")
        f.write("src_z " + f"{np.atleast_1d(case['src'][2])[0]:.17e}" + "\n")
        f.write("rec_x " + " ".join(f"{v:.17e}" for v in np.atleast_1d(case["rec"][0])) + "\n")
        f.write("rec_y " + " ".join(f"{v:.17e}" for v in np.atleast_1d(case["rec"][1])) + "\n")
        f.write("rec_z " + f"{np.atleast_1d(case['rec'][2])[0]:.17e}" + "\n")
        f.write("freq " + " ".join(f"{v:.17e}" for v in case["freqs"]) + "\n")


def write_ref_csv(path, data):
    """data: dict ab -> (nFreq, nOff) complex array."""
    with open(path, "w", encoding="utf-8") as f:
        f.write("ab,freq_idx,rec_idx,re,im\n")
        for ab, arr in data.items():
            nFreq, nOff = arr.shape
            for iF in range(nFreq):
                for iO in range(nOff):
                    v = arr[iF, iO]
                    f.write(f"{ab},{iF},{iO},{v.real:.17e},{v.imag:.17e}\n")


def main():
    for case in CASES:
        write_model_file(case)
        ref_empy, ref_me = {}, {}
        case_worst = 0.0
        for ab in case["abs"]:
            em_me = run_layeredmod(case, ab)
            em_py = np.atleast_2d(run_empymod(case, ab)).reshape(em_me.shape)
            ref_empy[ab] = em_py
            ref_me[ab] = em_me
            # 相对误差 (对微小值加基准保护, 与 C++ 测试的判据一致)
            scale = max(np.abs(em_py).max(), 1e-300)
            rel = np.abs(em_me - em_py) / (np.abs(em_py) + scale * 1e-12)
            ab_worst = float(rel.max())
            case_worst = max(case_worst, ab_worst)
            if ab_worst > case["tol"]:
                print(f"  !! {case['name']} ab={ab} max_rel={ab_worst:.3e} 超过容差 {case['tol']:.1e}")
        print(f"{case['name']}: worst rel err = {case_worst:.3e} (tol {case['tol']:.1e})")
        write_ref_csv(os.path.join(OUT_DIR, f"ref_empymod_{case['name']}.csv"), ref_empy)
        if case["name"] == "case0_air":
            write_ref_csv(os.path.join(OUT_DIR, f"ref_lmodpy_{case['name']}.csv"), ref_me)

    # ---- 导出 DLF 滤波系数, 供嵌入 layeredmod.h ----
    def fmt(arr):
        return ",\n".join(", ".join(f"{v:.17e}" for v in arr[i:i + 4])
                         for i in range(0, len(arr), 4))

    hk, fk = DLF_HANKEL, DLF_FOURIER
    inc = []
    inc.append(f"static const double DLF_HK101_FACTOR = {float(np.squeeze(hk.factor)):.17e};")
    inc.append(f"static const double DLF_HK101_BASE[] = {{\n{fmt(hk.base)}\n}};")
    inc.append(f"static const double DLF_HK101_J0[] = {{\n{fmt(hk.j0)}\n}};")
    inc.append(f"static const double DLF_HK101_J1[] = {{\n{fmt(hk.j1)}\n}};")
    inc.append(f"static const double DLF_FK81_FACTOR = {float(np.squeeze(fk.factor)):.17e};")
    inc.append(f"static const double DLF_FK81_BASE[] = {{\n{fmt(fk.base)}\n}};")
    inc.append(f"static const double DLF_FK81_SIN[] = {{\n{fmt(fk.sin)}\n}};")
    inc.append(f"static const double DLF_FK81_COS[] = {{\n{fmt(fk.cos)}\n}};")
    with open(os.path.join(OUT_DIR, "dlf_arrays.inc"), "w", encoding="utf-8") as f:
        f.write("\n".join(inc) + "\n")
    print("dlf_arrays.inc written.")


if __name__ == "__main__":
    main()
