矢量有限元最后构成方程组为：
$$\mathbf{A}\mathbf{E}_s=\mathbf{B},$$
其中$\mathbf{A} = \sum^{N_e}_i \mathbf{C}_i( K+ j\omega\mu_i \sigma_i  \mathbf{M}  )\mathbf{C}_i^T$为矩阵, 
$\mathbf{E}_s$为待求解矢量，
$\mathbf{B} = \sum^{N_e}_i \mathbf{C}_i( -j\omega\mu_i \Delta\sigma_{i}  \mathbf{M}  )\mathbf{C}_i^T \mathbf{E}_p$为矢量。

对于FE-IE方法,观测点接收响应由下式子确定：
$$\begin{align*}
\mathbf{H}_s(r) = \mathbf{L}(\mathbf{E}_s + \mathbf{E}_p)
=\int_{footprint} \Delta\sigma\mathbf{G}_J^H(r', r) (\mathbf{E}_s(r')+\mathbf{E}_p(r')) dv
\tag{C08}
\end{align*}$$
其中$\mathbf{G}_J^H(r', r)$为$r'$处电流源($J$)在$r$处的磁场(($H$))格林函数，
$\mathbf{L}$为观测点接收响应矩阵，$\mathbf{E}_s(r'),\mathbf{E}_p(r')$为$r'$处的二次场和一次场。
对于非一次场的计算单元(空气单元)，$\Delta\sigma_{i}$为0，因此FE-IE方法不需要计算一次场计算的背景单元，对于航空全空间背景，即不需要计算$\mathbf{E}_s^{air}$。

因为正演求解不需要空中的二次场分布$\mathbf{E}_s^{air}$，而空气中单元的右端项$\Delta\sigma_{i}$为0，所以$\mathbf{B}$为0，因此方程组变为：
$$
\begin{align*}
\begin{bmatrix}
\mathbf{A}_1 & \mathbf{V} \\
\mathbf{V}^T & \mathbf{A}_2
\end{bmatrix}
\begin{bmatrix}
\mathbf{E}_s^{g} \\
\mathbf{E}_s^{a}
\end{bmatrix}
=
\begin{bmatrix}
\mathbf{B}_1 \\
\mathbf{0}
\end{bmatrix}
\end{align*}
$$
其中$\mathbf{A}_1, \mathbf{A}_2$ 都是对称正定矩阵，$\mathbf{V}$为矩阵，$\mathbf{B}_1$为矢量。
$\mathbf{E}_s^{g} $为地表及以下的二次场, $\mathbf{E}_s^{a} $为仅涉及空气单元的二次场，
理论上来说，$\mathbf{E}_s^{a} $是不需要正演求解的。

请问有没有什么办法可以避免求解大型稀疏方程组$\mathbf{A}\mathbf{E}_s=\mathbf{B}$，快速计算得到$\mathbf{E}_s^g$，从而得到$\mathbf{H}_s(r)$? (问deepseek)

### 我的想法，结合 Sherman–Morrison Woodbury
对矩阵A做LU分解
$$
\begin{align*}
\begin{bmatrix}
\mathbf{A}_1 & \mathbf{V} \\
\mathbf{V}^T & \mathbf{A}_2
\end{bmatrix}
=
\begin{bmatrix}
\mathbf{I} & \mathbf{0} \\
\mathbf{V}^T \mathbf{A}_1^{-1} & \mathbf{I} 
\end{bmatrix}
\begin{bmatrix}
\mathbf{A}_1 & \mathbf{V} \\
0 & \mathbf{A}_2 - \mathbf{V}^T \mathbf{A}_1^{-1} \mathbf{V}
\end{bmatrix}
=
\mathbf{L} \mathbf{U}
\end{align*}
$$
- 1.前代，求解方程$\mathbf{L} \mathbf{\eta} = \mathbf{B}$,则有：
$$\begin{align*}
\mathbf{\eta}_1 &= \mathbf{B}_1 \\
\mathbf{\eta}_2 &= \mathbf{V}^T \mathbf{A}_1^{-1} \mathbf{\eta}_1 = \mathbf{V}^T \mathbf{A}_1^{-1} \mathbf{B}_1
\end{align*}$$

- 2.回代，求解方程$\mathbf{U} \mathbf{E}_s = \mathbf{\eta}$,则有：
$$\begin{align*}
\mathbf{E}_s^a
    &= (\mathbf{A}_2 - \mathbf{V}^T \mathbf{A}_1^{-1} \mathbf{V})^{-1} \mathbf{\eta}_2 
    &= (\mathbf{A}_2 - \mathbf{V}^T \mathbf{A}_1^{-1} \mathbf{V})^{-1} \mathbf{V}^T \mathbf{A}_1^{-1} \mathbf{B}_1,\\
\mathbf{E}_s^g 
    &= \mathbf{A}_1^{-1} (\mathbf{B}_1 - \mathbf{V} \mathbf{E}_s^a)
    &= \mathbf{A}_1^{-1} (\mathbf{B}_1 - \mathbf{V} (\mathbf{A}_2 - \mathbf{V}^T \mathbf{A}_1^{-1} \mathbf{V})^{-1} \mathbf{V}^T \mathbf{A}_1^{-1} \mathbf{B}_1)
\end{align*}$$

### deepseek的回答
核心方法：Schur Complement (舒尔补) 方法
该方法的核心思想是 通过高斯消元法，从整个方程组中消去空气未知量 $\mathbf{E}_s^a$，得到一个只关于大地未知量 $\mathbf{E}_s^g$ 的、规模更小的等效方程组。

推导过程如下：

写出分块方程：

从第一个块行： $\mathbf{A}_1 \mathbf{E}_s^g + \mathbf{V} \mathbf{E}_s^a = \mathbf{B}_1$ ...(1)

从第二个块行： $\mathbf{V}^T \mathbf{E}_s^g + \mathbf{A}_2 \mathbf{E}_s^a = \mathbf{0}$ ...(2)

从方程 (2) 中解出 $\mathbf{E}_s^a$：
$\mathbf{A}_2 \mathbf{E}_s^a = -\mathbf{V}^T \mathbf{E}_s^g$
因为 $\mathbf{A}_2$ 是对称正定矩阵，它是可逆的。
$\mathbf{E}_s^a = -\mathbf{A}_2^{-1} \mathbf{V}^T \mathbf{E}_s^g$ ...(3)
这个等式具有清晰的物理意义：空气中的二次场 $\mathbf{E}_s^a$ 是由地表及以下介质中的二次场 $\mathbf{E}_s^g$ 作为源“辐射”上去的。$\mathbf{A}_2^{-1} \mathbf{V}^T$ 可以被理解为一种“传输算子”。

将表达式 (3) 代入方程 (1) 中，消去 $\mathbf{E}_s^a$：
$$\begin{align*}
\mathbf{A}_1 \mathbf{E}_s^g + \mathbf{V} (-\mathbf{A}_2^{-1} \mathbf{V}^T \mathbf{E}_s^g) = (\mathbf{A}_1 - \mathbf{V} \mathbf{A}_2^{-1} \mathbf{V}^T) \mathbf{E}_s^g  = \mathbf{B}_1,
\end{align*}$$

方程 (4) 就是最终的 Schur Complement 系统。这个新方程组的系数矩阵通常被称为 Schur Complement Matrix：
$$\mathbf{S} = \mathbf{A}_1 - \mathbf{V} \mathbf{A}_2^{-1} \mathbf{V}^T$$

现在，您只需要求解这个规模小得多的方程组 $\mathbf{S} \mathbf{E}_s^g = \mathbf{B}_1$ 即可得到大地中的二次场 $\mathbf{E}_s^g$。

如何快速计算与求解？
虽然我们避免了求解 $\mathbf{E}_s^a$，但新的挑战是矩阵 $\mathbf{S}$ 是稠密的（因为 $\mathbf{A}_2^{-1}$ 是稠密的），并且其构造涉及到求解关于 $\mathbf{A}_2$ 的线性系统。以下是解决这些问题的实用策略：

### mine,我的想法
构造迭代算子,因为
$$
\mathbf{S} = \mathbf{A}_1 - \mathbf{V} \mathbf{A}_2^{-1} \mathbf{V}^T
$$



### 迭代求解器 (Iterative Solver)：

我们不需要显式地构造出稠密的矩阵 $\mathbf{S}$。

对于迭代求解器（如Krylov子空间方法：Conjugate Gradient, GMRES, BiCGSTAB），
只需要提供 矩阵-向量乘积 (Matrix-Vector Product) 操作，即给定一个向量 $\mathbf{x}$，计算
$$\mathbf{S}\mathbf{x} = \mathbf{A}_1\mathbf{x} - \mathbf{V} (\mathbf{A}_2^{-1} (\mathbf{V}^T \mathbf{x}))$$

这个计算过程可以分解为几步高效的运算：
- a. 计算 $\mathbf{y}_1 = \mathbf{V}^T \mathbf{x}$ （稀疏矩阵乘向量）
- b. 求解 $\mathbf{A}_2 \mathbf{y}_2 = \mathbf{y}_1$ 得到 $\mathbf{y}_2 = \mathbf{A}_2^{-1} \mathbf{y}_1$ （核心步骤）
- c. 计算 $\mathbf{y}_3 = \mathbf{V} \mathbf{y}_2$ （稀疏矩阵乘向量）
- d. 计算 $\mathbf{S}\mathbf{x} = \mathbf{A}_1\mathbf{x} - \mathbf{y}_3$ （稀疏矩阵乘向量）

高效求解 $\mathbf{A}_2 \mathbf{y}_2 = \mathbf{y}_1$：

$\mathbf{A}_2$ 是空气区域的有限元矩阵。由于空气中没有源（右端项为0），且电导率 $\sigma=0$，矩阵 $\mathbf{A}_2$ 通常是非常良态 (well-conditioned) 且对称正定的。

对于这一步，可以使用：

直接法：如果空气部分网格规模不大，可以对 $\mathbf{A}_2$ 进行一次 Cholesky 分解 ($\mathbf{A}_2 = \mathbf{L}\mathbf{L}^T$)，后续每次求解只需要一次前代和回代，速度极快。这是效率最高的方法。

迭代法：如果空气区域也很大，可以用CG法等迭代法求解，并且由于其良态性，收敛会非常快。可以结合不完全Cholesky分解作为预条件子(Preconditioner)来加速。

最终计算磁场响应：
一旦通过求解Schur Complement系统得到 $\mathbf{E}_s^g$，您可以按需计算空气中的 $\mathbf{E}_s^a$（使用公式(3)），但通常不需要。
直接代入您的(C08)公式计算磁场响应即可。注意积分区域 $footprint$ 只包括地下异常体区域（$\Delta\sigma \neq 0$的地方）和空气-地表交界面的单元（如果一次场 $\mathbf{E}p$ 在此不连续需要特殊处理）。空气中的单元对积分没有贡献（因为 $\Delta\sigma{air} = 0$）。