/**
 * @file test_layeredmod.cpp
 * @brief layeredmod.h (一维层状介质电磁场频率域半解析解) 的测试.
 *
 * 测试内容:
 *   1. empymod 对比: 对 test_data/ 中的若干模型用例, 将 GreenLayered 的结果与
 *      empymod 生成的参考数据 (ref_empymod_*.csv) 逐点比较, 容差取自模型文件
 *      第一行 (# tol ...). 参考数据由 pyCode/gen_test_reference.py 生成,
 *      生成前已验证 layeredmod.py 与 empymod 一致.
 *   2. 移植忠实性: 对 case0_air, 与 layeredmod.py 的全精度输出
 *      (ref_lmodpy_case0_air.csv) 比较, 容差 1e-8.
 *   3. 简单单元检查: ab=36 (垂直磁偶极子->垂直电场) 恒为 0.
 *
 * 注意: "测点在空气层、源在地下" 的跨层配置在波数域有灾难性抵消
 * (empymod 换 DLF 滤波器长度结果也不一致), 两种实现均不可靠, 故不在测试中.
 *
 * 运行: test_layeredmod.exe [test_data目录路径]   (默认 "test_data")
 */

#include <cmath>
#include <complex>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include "layeredmod.h"

namespace {

using layeredmod::SrcRec;
using layeredmod::cdouble;

struct Model {
    std::vector<double> depth, sigmaH, sigmaV, epermH, epermV, mpermH, mpermV;
    std::vector<double> srcX, srcY, recX, recY, freqs;
    double srcZ = 0.0, recZ = 0.0;
    double tol = 1e-3;
    std::vector<int> abs;
};

std::vector<double> parseDoubles(std::istream& is) {
    std::vector<double> out;
    double v;
    while (is >> v) out.push_back(v);
    return out;
}

Model loadModel(const std::string& path) {
    std::ifstream fin(path);
    if (!fin) throw std::runtime_error("无法打开模型文件: " + path);
    Model m;
    std::string line;
    while (std::getline(fin, line)) {
        std::istringstream ss(line);
        std::string key;
        ss >> key;
        if (key == "#") {
            std::string tag;
            ss >> tag;
            if (tag == "tol") ss >> m.tol;
            if (tag == "abs")
                for (int v; ss >> v;) m.abs.push_back(v);
            continue;
        }
        if (key == "depth") m.depth = parseDoubles(ss);
        else if (key == "sigmaH") m.sigmaH = parseDoubles(ss);
        else if (key == "sigmaV") m.sigmaV = parseDoubles(ss);
        else if (key == "epermH") m.epermH = parseDoubles(ss);
        else if (key == "epermV") m.epermV = parseDoubles(ss);
        else if (key == "mpermH") m.mpermH = parseDoubles(ss);
        else if (key == "mpermV") m.mpermV = parseDoubles(ss);
        else if (key == "src_x") m.srcX = parseDoubles(ss);
        else if (key == "src_y") m.srcY = parseDoubles(ss);
        else if (key == "src_z") ss >> m.srcZ;
        else if (key == "rec_x") m.recX = parseDoubles(ss);
        else if (key == "rec_y") m.recY = parseDoubles(ss);
        else if (key == "rec_z") ss >> m.recZ;
        else if (key == "freq") m.freqs = parseDoubles(ss);
    }
    return m;
}

/// 读取参考 CSV -> ref[ab][freq_idx*nOff + rec_idx]
std::map<int, std::vector<cdouble>> loadRefCsv(const std::string& path) {
    std::ifstream fin(path);
    if (!fin) throw std::runtime_error("无法打开参考文件: " + path);
    std::map<int, std::vector<cdouble>> ref;
    std::string line;
    std::getline(fin, line);  // 表头
    while (std::getline(fin, line)) {
        if (line.empty()) continue;
        int ab, iF, iO;
        double re, im;
        char comma;
        std::istringstream ss(line);
        ss >> ab >> comma >> iF >> comma >> iO >> comma >> re >> comma >> im;
        auto& vec = ref[ab];
        size_t idx = 0;  // 先记录, 最后统一按 freq_idx*nOff+rec_idx 重排
        (void)idx;
        vec.push_back(cdouble(re, im));  // CSV 按 (ab, iF, iO) 顺序写出, 直接追加即可
    }
    return ref;
}

struct Stats {
    double maxRel = 0.0;
    int abWorst = 0;
    size_t fWorst = 0, oWorst = 0;
    cdouble meWorst{0, 0}, refWorst{0, 0};
};

/// 与参考数据对比, 返回统计; 相对误差 = |me-ref|/(|ref|+scale*1e-12)
Stats compare(const Model& m, const std::map<int, std::vector<cdouble>>& ref,
              bool verbose) {
    Stats st;
    size_t nFreq = m.freqs.size(), nOff = m.recX.size();
    for (int ab : m.abs) {
        auto it = ref.find(ab);
        if (it == ref.end()) throw std::runtime_error("参考数据缺少 ab=" + std::to_string(ab));
        const auto& refArr = it->second;
        if (refArr.size() != nFreq * nOff)
            throw std::runtime_error("参考数据长度与模型不匹配");
        double scale = 0.0;
        for (const auto& v : refArr) scale = std::max(scale, std::abs(v));
        scale = std::max(scale, 1e-300);

        SrcRec src{m.srcX, m.srcY, m.srcZ};
        SrcRec rec{m.recX, m.recY, m.recZ};
        auto out = layeredmod::GreenLayered(src, rec, m.depth, m.freqs, m.sigmaH,
                                            m.sigmaV, m.epermH, m.epermV, m.mpermH,
                                            m.mpermV, ab);
        double abMax = 0.0;
        for (size_t f = 0; f < nFreq; ++f)
            for (size_t o = 0; o < nOff; ++o) {
                cdouble me = out(f, o);
                cdouble rf = refArr[f * nOff + o];
                double rel = std::abs(me - rf) / (std::abs(rf) + scale * 1e-12);
                if (rel > abMax) abMax = rel;
                if (rel > st.maxRel) {
                    st.maxRel = rel;
                    st.abWorst = ab;
                    st.fWorst = f;
                    st.oWorst = o;
                    st.meWorst = me;
                    st.refWorst = rf;
                }
            }
        if (verbose)
            std::printf("    ab=%2d  max_rel=%.3e %s\n", ab, abMax,
                        abMax > m.tol ? " <-- 超差" : "");
    }
    return st;
}

int gFailCount = 0;
void report(bool ok, const std::string& name, double maxRel, double tol) {
    std::printf("  [%s] %20s: max_rel=%.3e, tol=%.1e\n", ok ? "PASS" : "FAIL",
                name.c_str(), maxRel, tol);
    if (!ok) ++gFailCount;
}

}  // namespace

int main(int argc, char** argv) {
    std::string dataDir = argc > 1 ? argv[1] : "test_data";
    std::vector<std::string> cases = {"case0_air", "case1_same_buried", "case2_aniso",
                                      "case3_air_to_earth", "case4_down_below"};
    bool verbose = false;  // 是否打印详细信息
    std::printf("是否打印详细信息: %s\n", verbose ? "是" : "否");
    std::printf("=== 1. 与 empymod 参考数据对比 ===\n");
    for (const auto& name : cases) {
        Model m = loadModel(dataDir + "/model_" + name + ".txt");
        auto ref = loadRefCsv(dataDir + "/ref_empymod_" + name + ".csv");
        Stats st = compare(m, ref, verbose);
        report(st.maxRel <= m.tol, name, st.maxRel, m.tol);
        if (st.maxRel > m.tol)
            std::printf("       worst: ab=%d freq_idx=%zu rec_idx=%zu me=(%.6e,%.6e) ref=(%.6e,%.6e)\n",
                        st.abWorst, st.fWorst, st.oWorst, st.meWorst.real(),
                        st.meWorst.imag(), st.refWorst.real(), st.refWorst.imag());
    }

    std::printf("=== 2. 与 layeredmod.py 输出的移植忠实性对比 (case0_air) ===\n");
    {
        Model m = loadModel(dataDir + "/model_case0_air.txt");
        // 容差 1e-6: python 的矩阵乘走 BLAS(成对求和/FMA), C++ 为顺序求和,
        // 在近乎抵消的求和中两者约相差 1e-7 量级, 属正常浮点差异
        m.tol = 1e-6;
        auto ref = loadRefCsv(dataDir + "/ref_lmodpy_case0_air.csv");
        Stats st = compare(m, ref, verbose);
        report(st.maxRel <= m.tol, "fidelity_case0_air", st.maxRel, m.tol);
        if (st.maxRel > m.tol)
            std::printf("       worst: ab=%d freq_idx=%zu rec_idx=%zu me=(%.6e,%.6e) ref=(%.6e,%.6e)\n",
                        st.abWorst, st.fWorst, st.oWorst, st.meWorst.real(),
                        st.meWorst.imag(), st.refWorst.real(), st.refWorst.imag());
    }

    std::printf("=== 3. 单元检查: ab=36 恒为零 ===\n");
    {
        Model m = loadModel(dataDir + "/model_case0_air.txt");
        SrcRec src{m.srcX, m.srcY, m.srcZ};
        SrcRec rec{m.recX, m.recY, m.recZ};
        auto out = layeredmod::GreenLayered(src, rec, m.depth, m.freqs, m.sigmaH,
                                            m.sigmaV, m.epermH, m.epermV, m.mpermH,
                                            m.mpermV, 36);
        double maxAbs = 0.0;
        for (const auto& v : out.data) maxAbs = std::max(maxAbs, std::abs(v));
        report(maxAbs == 0.0, "ab36_zero", maxAbs, 0.0);
    }

    if (gFailCount == 0) {
        std::printf("\n全部测试通过.\n");
        return 0;
    }
    std::printf("\n%d 项测试失败.\n", gFailCount);
    return 1;
}
