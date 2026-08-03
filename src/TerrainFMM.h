#ifndef TerrainFMM_H
#define TerrainFMM_H

#include <vector>
#include <queue>
#include <cmath>
#include <limits>
#include <algorithm>

class TerrainFMM {
    // DEM数据
    std::vector<double> dem_;      // 高程值，NAN表示空洞
    std::vector<char> known_;      // 0=未知, 1=已知(原始数据), 2=已填充
    int nx_, ny_;
    double x0_, y0_, dx_, dy_;
    
    inline int idx(int i, int j) const { return j * nx_ + i; }
    inline bool inside(int i, int j) const { 
        return i >= 0 && i < nx_ && j >= 0 && j < ny_; 
    }
    
    // 二维欧氏距离
    inline double dist(int i1, int j1, int i2, int j2) const {
        double dx = (i1 - i2) * dx_;
        double dy = (j1 - j2) * dy_;
        return std::sqrt(dx*dx + dy*dy);
    }

public:
    TerrainFMM(const std::vector<double>& dem, 
               int nx, int ny, 
               double x0, double y0, 
               double dx, double dy)
        : dem_(dem), nx_(nx), ny_(ny), 
          x0_(x0), y0_(y0), dx_(dx), dy_(dy) {
        known_.assign(nx_ * ny_, 0);
        for (size_t i = 0; i < dem_.size(); ++i) {
            if (!std::isnan(dem_[i])) known_[i] = 1;
        }
    }
    
    // 核心FMM算法
    void fill(double maxDist = std::numeric_limits<double>::max()) {
        // 优先队列: (到已知点的距离, 线性索引)
        using Node = std::pair<double, int>;
        std::priority_queue<Node, std::vector<Node>, std::greater<Node>> heap;
        
        std::vector<double> dist(nx_ * ny_, std::numeric_limits<double>::max());
        
        // 初始化：所有已知点入队，距离为0
        for (int j = 0; j < ny_; ++j) {
            for (int i = 0; i < nx_; ++i) {
                int id = idx(i, j);
                if (known_[id] == 1) {
                    dist[id] = 0.0;
                    heap.push({0.0, id});
                }
            }
        }
        
        // 8邻域方向
        const int di[8] = {-1, 1, 0, 0, -1, -1, 1, 1};
        const int dj[8] = {0, 0, -1, 1, -1, 1, -1, 1};
        const double step[8] = {dx_, dx_, dy_, dy_, 
                                std::hypot(dx_,dy_), std::hypot(dx_,dy_),
                                std::hypot(dx_,dy_), std::hypot(dx_,dy_)};
        
        // 快速行进主循环
        while (!heap.empty()) {
            auto [d, curIdx] = heap.top();
            heap.pop();
            
            if (d > dist[curIdx]) continue;  // 过期条目
            if (d > maxDist) break;          // 超过最大填充距离
            
            int i = curIdx % nx_;
            int j = curIdx / nx_;
            
            // 传播到8邻域
            for (int k = 0; k < 8; ++k) {
                int ni = i + di[k];
                int nj = j + dj[k];
                if (!inside(ni, nj)) continue;
                
                int nIdx = idx(ni, nj);
                double newDist = d + step[k];
                
                if (newDist < dist[nIdx]) {
                    dist[nIdx] = newDist;
                    
                    // 填充高程：加权平均已知邻点
                    if (known_[nIdx] == 0) {
                        interpolateAt(ni, nj, dist);
                        known_[nIdx] = 2;  // 标记为已填充
                    }
                    
                    heap.push({newDist, nIdx});
                }
            }
        }
    }
    
    // 获取填充后的DEM
    const std::vector<double>& getDEM() const { return dem_; }
    
    // 检查某点是否被填充
    bool isFilled(int i, int j) const {
        return inside(i, j) && known_[idx(i, j)] == 2;
    }

private:
    // 基于距离加权的高程插值
    void interpolateAt(int i, int j, const std::vector<double>& distMap) {
        // 收集已知邻点（8邻域）
        const int di[8] = {-1, 1, 0, 0, -1, -1, 1, 1};
        const int dj[8] = {0, 0, -1, 1, -1, 1, -1, 1};
        
        int pIdx = idx(i, j);
        double Tp = distMap[pIdx];        // 当前待填点的到达时间
        double weightSum = 0;
        double zSum = 0;
        
        for (int k = 0; k < 8; ++k) {
            int ni = i + di[k];
            int nj = j + dj[k];
            if (!inside(ni, nj)) continue;
            
            int nIdx = idx(ni, nj);
            if (known_[nIdx] == 0) continue;  // 跳过未知点
            double Tq = distMap[nIdx];
            if (Tq > 1e10) continue;  // 未到达的点
            
            // 权重：距离越近权重越大，避免除零
            // double w = 1.0 / (Tq + 1e-6); #错的

            // dst: 几何距离平方的倒数（d0 = 1）
            double geo2 = di[k]*di[k] + dj[k]*dj[k];  // 1 或 2
            double dst = 1.0 / geo2;

            // lev: 水平集差（T0 = 1）
            double lev = 1.0 / (1.0 + std::fabs(Tp - Tq));

            double w = dst * lev;

            weightSum += w;
            zSum += w * dem_[nIdx];
        }
        
        if (weightSum > 0) {
            dem_[idx(i, j)] = zSum / weightSum;
        } else {
            //  fallback：用最近已知点
            dem_[idx(i, j)] = findNearestKnown(i, j);
        }
    }
    
    // 找最近的已知点（暴力搜索，仅fallback用）
    double findNearestKnown(int i, int j) {
        double minDist = std::numeric_limits<double>::max();
        double z = 0;
        
        for (int r = 1; r < std::max(nx_, ny_); ++r) {
            for (int dj = -r; dj <= r; ++dj) {
                for (int di = -r; di <= r; ++di) {
                    if (std::abs(di) != r && std::abs(dj) != r) continue;
                    int ni = i + di, nj = j + dj;
                    if (!inside(ni, nj)) continue;
                    int nIdx = idx(ni, nj);
                    if (known_[nIdx] > 0) {
                        double d = std::hypot(di*dx_, dj*dy_);
                        if (d < minDist) {
                            minDist = d;
                            z = dem_[nIdx];
                        }
                    }
                }
            }
            if (minDist < std::numeric_limits<double>::max()) break;
        }
        return z;
    }
};

#endif