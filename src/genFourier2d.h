/**
 * 基于二维傅里叶级数的二维区块生成与内部点判断（C语言版）
 *
 * 原理：参数化傅里叶级数描述闭合曲线
 *   x(t) = cx + a0*cos(t) + Σ[a_n*cos(n*t) + b_n*sin(n*t)]
 *   y(t) = cy + c0*sin(t) + Σ[c_n*cos(n*t) + d_n*sin(n*t)]
 *
 * 点在内部判断：射线法（Ray Casting）
 */

#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

/* 傅里叶系数结构体 */
typedef struct {
    double cx, cy;          /* 区块中心 */
    double a0, c0;          /* 基础半径（0次项） */
    int max_harmonic;       /* 最大谐波次数 */
    double *a;              /* x(t) 余弦系数 */
    double *b;              /* x(t) 正弦系数 */
    double *c;              /* y(t) 余弦系数 */
    double *d;              /* y(t) 正弦系数 */
} FourierCoeffs;

/**
 * 初始化并随机生成傅里叶级数系数
 *
 * @param fc            输出的系数结构体指针
 * @param cx, cy        区块中心坐标
 * @param base_radius   基础半径，决定区块大致尺度
 * @param max_harmonic  最大谐波次数（>=1）
 * @param amplitude_scale 高频振幅衰减控制因子（建议 0.5~2.0）
 * @param seed          随机数种子，0 表示用当前时间
 * @return              0 成功，-1 失败
 */
int init_fourier_coeffs(
    FourierCoeffs *fc,
    double cx, double cy,
    double base_radius,
    int max_harmonic,
    double amplitude_scale,
    unsigned int seed)
{
    int i, n;
    double decay;

    if (fc == NULL || max_harmonic < 1) {
        return -1;
    }

    fc->cx = cx;
    fc->cy = cy;
    fc->a0 = base_radius;
    fc->c0 = base_radius;
    fc->max_harmonic = max_harmonic;

    fc->a = (double *)malloc(max_harmonic * sizeof(double));
    fc->b = (double *)malloc(max_harmonic * sizeof(double));
    fc->c = (double *)malloc(max_harmonic * sizeof(double));
    fc->d = (double *)malloc(max_harmonic * sizeof(double));

    if (fc->a == NULL || fc->b == NULL || fc->c == NULL || fc->d == NULL) {
        free(fc->a); free(fc->b); free(fc->c); free(fc->d);
        return -1;
    }

    if (seed == 0) {
        seed = (unsigned int)time(NULL);
    }
    srand(seed);

    for (i = 0; i < max_harmonic; i++) {
        n = i + 1;
        decay = amplitude_scale / pow((double)n, 1.2);

        /* rand() / RAND_MAX 得到 [0,1]，映射到 [-decay, decay] */
        fc->a[i] = ((double)rand() / RAND_MAX * 2.0 - 1.0) * decay * base_radius * 0.3;
        fc->b[i] = ((double)rand() / RAND_MAX * 2.0 - 1.0) * decay * base_radius * 0.3;
        fc->c[i] = ((double)rand() / RAND_MAX * 2.0 - 1.0) * decay * base_radius * 0.3;
        fc->d[i] = ((double)rand() / RAND_MAX * 2.0 - 1.0) * decay * base_radius * 0.3;
    }

    return 0;
}

/**
 * 释放傅里叶系数结构体内存的函数
 */
void free_fourier_coeffs(FourierCoeffs *fc)
{
    if (fc == NULL) return;
    free(fc->a); fc->a = NULL;
    free(fc->b); fc->b = NULL;
    free(fc->c); fc->c = NULL;
    free(fc->d); fc->d = NULL;
    fc->max_harmonic = 0;
}

/**
 * 根据傅里叶系数计算区块边界点坐标
 *
 * 调用者需保证 x, y 数组长度 >= num_points
 *
 * @param fc           傅里叶系数
 * @param num_points   采样点数
 * @param x, y         输出数组（由调用者预先分配）
 */
void compute_boundary(
    const FourierCoeffs *fc,
    int num_points,
    double *x,
    double *y)
{
    int i, n;
    double t, dt;

    if (fc == NULL || x == NULL || y == NULL || num_points <= 0) {
        return;
    }

    dt = 2.0 * M_PI / num_points;

    for (i = 0; i < num_points; i++) {
        t = i * dt;

        x[i] = fc->cx + fc->a0 * cos(t);
        y[i] = fc->cy + fc->c0 * sin(t);

        for (n = 0; n < fc->max_harmonic; n++) {
            double nn = (double)(n + 1);
            x[i] += fc->a[n] * cos(nn * t) + fc->b[n] * sin(nn * t);
            y[i] += fc->c[n] * cos(nn * t) + fc->d[n] * sin(nn * t);
        }
    }
}

/**
 * 判断点 (x1, y1) 是否在傅里叶区块内部（射线法）
 *
 * @param x1, y1       待判断点坐标
 * @param fc           傅里叶系数
 * @param num_points   边界采样点数（越多越精确）
 * @return             1 表示在内部（含边界），0 表示在外部
 */
int point_in_boundary(
    double x1,
    double y1,
    const FourierCoeffs *fc,
    int num_points)
{
    int i;
    int inside = 0;
    double *xb = NULL;
    double *yb = NULL;
    double x1_i, y1_i, x2_i, y2_i;
    double x_intersect;

    if (fc == NULL || num_points <= 0) {
        return 0;
    }

    /* 分配临时内存计算边界 */
    xb = (double *)malloc(num_points * sizeof(double));
    yb = (double *)malloc(num_points * sizeof(double));
    if (xb == NULL || yb == NULL) {
        free(xb);
        free(yb);
        return 0;
    }

    compute_boundary(fc, num_points, xb, yb);

    /* 射线法：遍历每条边 (i -> i+1)，最后一个点连回第一个点 */
    for (i = 0; i < num_points; i++) {
        x1_i = xb[i];
        y1_i = yb[i];
        x2_i = xb[(i + 1) % num_points];
        y2_i = yb[(i + 1) % num_points];

        /* 检查点是否在顶点上 */
        if ((fabs(x1_i - x1) < 1e-12 && fabs(y1_i - y1) < 1e-12) ||
            (fabs(x2_i - x1) < 1e-12 && fabs(y2_i - y1) < 1e-12)) {
            free(xb);
            free(yb);
            return 1;
        }

        /* 判断边是否跨越点的水平射线 */
        if ((y1_i > y1) != (y2_i > y1)) {
            /* 计算边与水平射线 y=y1 的交点 x 坐标 */
            x_intersect = x1_i + (y1 - y1_i) * (x2_i - x1_i) / (y2_i - y1_i);

            if (fabs(x_intersect - x1) < 1e-12) {
                free(xb);
                free(yb);
                return 1;  /* 点在边界上 */
            }
            if (x_intersect > x1) {
                inside = !inside;
            }
        }
    }

    free(xb);
    free(yb);
    return inside;
}

/* ===================== 以下是测试代码 ===================== */

int test_genFourier2d(void)
{
    FourierCoeffs fc;
    int i;
    int result;

    /* 测试点 */
    double test_points[6][2] = {
        {0.0, 0.0},
        {15.0, 0.0},
        {-10.0, 5.0},
        {5.0, -8.0},
        {2.0, 12.0},
        {-5.0, -5.0}
    };

    /* 初始化随机系数（与 Python 版用相同的 seed=42，但 rand() 实现不同，结果不会完全一样） */
    if (init_fourier_coeffs(&fc, 0.0, 0.0, 10.0, 6, 1.2, 42) != 0) {
        printf("Failed to init coefficients.\n");
        return 1;
    }

    printf("Fourier coefficients initialized.\n");
    printf("Center: (%.2f, %.2f), Base radius: %.2f, Max harmonic: %d\n\n",
           fc.cx, fc.cy, fc.a0, fc.max_harmonic);

    /* 打印前几个系数看看 */
    printf("First 3 harmonics coefficients:\n");
    for (i = 0; i < 3 && i < fc.max_harmonic; i++) {
        printf("  n=%d: a=%+.4f, b=%+.4f, c=%+.4f, d=%+.4f\n",
               i + 1, fc.a[i], fc.b[i], fc.c[i], fc.d[i]);
    }
    printf("\n");

    /* 判断测试点 */
    printf("Point-in-boundary test results (num_points=512):\n");
    for (i = 0; i < 6; i++) {
        result = point_in_boundary(test_points[i][0], test_points[i][1], &fc, 512);
        printf("  Point (%6.1f, %6.1f) -> %s\n",
               test_points[i][0], test_points[i][1],
               result ? "Inside" : "Outside");
    }

    /* 用更高精度再测一遍 */
    printf("\nPoint-in-boundary test results (num_points=2048):\n");
    for (i = 0; i < 6; i++) {
        result = point_in_boundary(test_points[i][0], test_points[i][1], &fc, 2048);
        printf("  Point (%6.1f, %6.1f) -> %s\n",
               test_points[i][0], test_points[i][1],
               result ? "Inside" : "Outside");
    }

    /* 边界采样并输出到 CSV，方便你用 Python/MATLAB/Excel 绘图验证 */
    {
        int n = 512;
        double *xb = (double *)malloc(n * sizeof(double));
        double *yb = (double *)malloc(n * sizeof(double));
        FILE *fp = fopen("boundary.csv", "w");

        if (xb && yb && fp) {
            compute_boundary(&fc, n, xb, yb);
            fprintf(fp, "x,y\n");
            for (i = 0; i < n; i++) {
                fprintf(fp, "%.6f,%.6f\n", xb[i], yb[i]);
            }
            printf("\nBoundary points saved to boundary.csv (%d points)\n", n);
            fclose(fp);
        }
        free(xb);
        free(yb);
    }

    free_fourier_coeffs(&fc);
    return 0;
}
