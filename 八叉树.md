李金泰
lijintai2022@126.com
- [矢量有限元](#矢量有限元)
  - [控制方程](#控制方程)
  - [加权余量法](#加权余量法)
  - [有限元单元分析](#有限元单元分析)
  - [伽辽金法](#伽辽金法)
  - [矩阵的计算](#矩阵的计算)
  - [八叉树刚度矩阵和质量矩阵](#八叉树刚度矩阵和质量矩阵)
    - [面上额外棱边的加入](#面上额外棱边的加入)
    - [外棱边的细分](#外棱边的细分)
    - [矩阵计算](#矩阵计算)
  - [Apendix-A 旋度算子的矩阵形式](#apendix-a-旋度算子的矩阵形式)
- [Appendix-B 麦克斯韦方程组](#appendix-b-麦克斯韦方程组)
  - [电荷守恒定律](#电荷守恒定律)
  - [高斯定理](#高斯定理)
  - [磁通连续性原理（高斯磁定理）](#磁通连续性原理高斯磁定理)
  - [法拉第电磁感应定律](#法拉第电磁感应定律)
  - [安培环路定理](#安培环路定理)
  - [位移电流](#位移电流)
  - [安培-麦克斯韦定律](#安培-麦克斯韦定律)


## 矢量有限元
### 控制方程
时谐因子$e^{j\omega t}$下，频率域麦克斯韦方程组如下：
$$
\begin{align*}
\nabla\times\mathbf{E} &= -j\omega\mu\mathbf{H} \tag{1}\\
\nabla\times\mathbf{H} &= j\omega\epsilon\mathbf{E}+\mathbf{J} \tag{2}\\
\nabla\cdot\mathbf{D} &= \rho \tag{3}\\
\nabla\cdot\mathbf{H} &= 0 \tag{4}
\end{align*}
$$
其中$\mathbf{E}$是电场强度，$\mathbf{H}$是磁场强度，$\mathbf{J}=\sigma\mathbf{E}$是电流密度，$\mathbf{D}=\epsilon \mathbf{E}$是位移场，$\mathbf{B}=\mu\mathbf{H}$是磁感应强度，$\rho$是电荷密度，$\epsilon$是介电常数，单位法拉，$\mu$是磁导率，单位亨利，$\omega$是角频率。

为了避免场的奇异性，采用二次场方法，将场分为一次场和二次场，分别用下标$p$和$s$表示，得到
$$
\begin{align*}
\mathbf{E} &= \mathbf{E}_p + \mathbf{E}_s \tag{5}\\
\mathbf{H} &= \mathbf{H}_p + \mathbf{H}_s \tag{6}\\
\end{align*}
$$
将介质分为背景介质和介质中的变化部分，也分别用下标$p$和$s$表示，得到
$$
\begin{align*}
\epsilon &= \epsilon_p + \epsilon_s \tag{7}\\
\mu &= \mu_p + \mu_s \tag{8}\\
\end{align*}
$$
同时，将介质的物理性质分为背景介质和介质中的变化部分，也分别用下标$p$和$s$表示，得到背景环境下的电磁感应定律和安培-麦克斯韦定律如下：
$$
\begin{align*}
\nabla\times\mathbf{E}_p &= -j\omega\mu_p\mathbf{H}_p \tag{9}\\
\nabla\times\mathbf{H}_p &= j\omega\epsilon_p\mathbf{E}_p \tag{10} +\sigma_p\mathbf{E}_p\\
\end{align*}
$$
将公式5、6代入1、2。并进一步代入公式9、10，得到
$$
\begin{align*}
\nabla\times\mathbf{E}_s &= -j\omega\mu\mathbf{H}_s - j\omega(\mu-\mu_p)\mathbf{H}_p \tag{11}\\
\nabla\times\mathbf{H}_s &= (j\omega\epsilon+\sigma)\mathbf{E}_s + [j\omega(\epsilon-\epsilon_p)+(\sigma-\sigma_p)]\mathbf{E}_p \tag{12}\\
\end{align*}
$$
其中$\mathbf{E}_p[j\omega(\epsilon-\epsilon_p)+(\sigma-\sigma_p)]$为等效电流。
为求解电场强度$\mathbf{E}_s$为例，需消除磁场，对公式11进行旋度，得到
$$
\begin{align*}
\nabla\times(\nabla\times\mathbf{E}_s) &= -j\omega\mu\nabla\times\mathbf{H}_s - j\omega(\mu-\mu_p)\nabla\times\mathbf{H}_p \tag{13}\\
\end{align*}
$$
把公式12代入13， 设忽略位移电流，即$\epsilon\mathbf{E}=0$,可以得到
$$
\begin{align*}
\nabla\times\nabla\times\mathbf{E}_s  
+j\omega\mu\sigma\mathbf{E}_s + j\omega(\mu\sigma_s-\mu_s\sigma_p)\mathbf{E}_p =0\tag{14}
\end{align*}
$$
一般地，我们只认为异常体具有电导率异常$\sigma_s$，而磁导率异常$\mu_s$可以忽略，即$\mu_s=0$，得到

$$
\begin{align*}
\nabla\times\nabla\times\mathbf{E}_s  
+j\omega\mu\sigma\mathbf{E}_s + j\omega\mu\sigma_s\mathbf{E}_p =0 \tag{15}
\end{align*}
$$

### 加权余量法
为了求解公式15，我们采用加权余量法，选取测试函数$\mathbf{N}$将微分方程变换为积分方程，即
$$
\begin{align*}
R = \int_V \mathbf{N}\cdot[\nabla\times\nabla\times\mathbf{E}_s +j\omega\mu\sigma\mathbf{E}_s + j\omega\mu\sigma_s\mathbf{E}_p] dv=0 \tag{16}\\
\end{align*}
$$
其中$R$为加权余量，求解方程16，使得$R=0$时，其解，即为原方程15的解。

为了计算积分方程，我们将求解区域离散为$M$个单元，每个单元体积为$V^m$其中测试函数为$\mathbf{T}^m$，则公式16可以写为
$$\begin{align*}
R = \sum_{m=1}^M \int_{V^m} \mathbf{T}^m\cdot[\nabla\times\nabla\times\mathbf{E}_s +j\omega\mu\sigma\mathbf{E}_s + j\omega\mu\sigma_s\mathbf{E}_p] dv=0 \tag{17}\\
\end{align*}$$

为了消去公式17中的旋度项，我们引入辅助场$\mathbf{A}=\nabla\times\mathbf{E}_s,\quad \mathbf{B}=\mathbf{T}^m$，根据矢量恒等式$\nabla\cdot(\mathbf{A}\times\mathbf{B})=\mathbf{B}\cdot(\nabla\times\mathbf{A})-\mathbf{A}\cdot(\nabla\times \mathbf{B})$，令我们可以将公式17中双旋度项$\nabla\times\mathbf{A}=\nabla\times\nabla\times\mathbf{E}_s$消去，得到
$$\begin{align*}
R =& \sum_{m=1}^M \int_{V^m} \mathbf{T}^m\cdot[j\omega\mu\sigma\mathbf{E}_s + j\omega\mu\sigma_s\mathbf{E}_p] dv \tag{18-a}\\
&+\sum_{m=1}^M \int_{V^m} (\nabla\times\mathbf{E}_s)\cdot(\nabla\times\mathbf{T}^m)  dv \tag{18-b}\\
&+\sum_{m=1}^M \int_{V^m} \nabla\cdot(\nabla\times\mathbf{E}_s\times\mathbf{T}^m) dv \tag{18-c}\\
=&0 
\tag{18}\\
\end{align*}$$
其中公式18-b和18-c为消去双旋度引入。根据高斯公式$\int_V \nabla \cdot \mathbf{A}dv=\oint_S \mathbf{A}\cdot \mathbf{n}_sdS$将公式18-c 中散度的体积分转化为面积分。
- 面积分因为相邻单元面法向量$\mathbf{n}_s$方向相反, 全区域的内部积分互相抵消，仅在单元的边界上存在面积分;
- 设边界为无穷远，则在边界上场值本身为0。

因此整个18-c积分项目为0:
$$\sum_{m=1}^M \int_{V^m} \nabla\cdot(\nabla\times\mathbf{E}_s\times\mathbf{T}^m) dv =\oint_{S} (\nabla\times\mathbf{E}_s\times\mathbf{T}^m)\cdot \mathbf{n}_sdS =0 \tag{19}\\$$


则公式17可以整合为：
$$\begin{align*}
R &=\sum_{m=1}^M \int_{V^m} (\nabla\times\mathbf{E}_s)\cdot(\nabla\times\mathbf{T}^m) + j\omega\mu\sigma\mathbf{T}^m\cdot\mathbf{E}_s + j\omega\mu\sigma_s\mathbf{T}^m\cdot\mathbf{E}_p dv
&=0  \tag{20}\end{align*}$$


公式20相比于公式17，将双旋度项消去，将二阶导数转化为一阶导数，从而降低了求解难度。有限元从二阶导数变成一阶导数，对函数的要求降低了，构造有限元解的方法变多了；
但是对于测试函数的要求变高了，要求其必须存在一阶导数。

### 有限元单元分析
根据插值原理，选取恰当的基函数，可以将单元内的场参数化，即单元内的场可以表示为基函数和场系数（某些特定点的场值）的线性组合，对于矢量有限元方法，选取12个矢量基函数，其分别分布在单元的12个棱边上：
<!-- ![单元编号示意图](hexCell.png) -->
<center><figure>
    <center><img src="docs/hexCell.png" alt="单元编号示意图" width="300" height="300"></center>
    <!-- <center><img src="E:\Documents\Auther_JintaiPhD\code\VFEM\hexCell.png" alt="单元编号示意图" width="300" height="300"></center> -->
    <figcaption>图1. 单元编号示意图</figcaption>
</figure></center> 


$$\begin{align*}
\mathbf{E} = \sum_{i=0}^{11} \mathbf{N}_i E_i \tag{21}\\
\end{align*}$$

矢量基函数采用自然坐标（局部坐标），自然坐标与全局坐标之间的关系为：
$$\begin{align*}
x &= x_0 + \frac{l_x}{2}\xi, \quad -1<\xi<1, \tag{22}\\
y &= y_0 + \frac{l_y}{2}\eta, \quad -1<\eta<1,\tag{23}\\
z &= z_0 + \frac{l_z}{2}\zeta, \quad -1<\zeta<1,\tag{24}\\
\xi &= 2\frac{x-x_0}{l_x}, \tag{25}\\
\eta &= 2\frac{y-y_0}{l_y}, \tag{26}\\
\zeta &= 2\frac{z-z_0}{l_z}. \tag{27}\\
\end{align*}$$

其中$\xi,\eta,\zeta$为自然坐标，$x_0,y_0,z_0$为单元中心坐标，$l_x,l_y,l_z$为单元边长。

每个单元中，形函数的表达式为：
$$\begin{align*}
\mathbf{N}_i &= \frac{l_x}{8}(1+\eta_i\eta)(1+\zeta_i\zeta)\nabla\xi, \quad 0<=i<4 \tag{28}\\
\mathbf{N}_i &= \frac{l_y}{8}(1+\xi_i\xi)(1+\zeta_i\zeta)\nabla\eta, \quad 4<=i<8  \tag{29}\\
\mathbf{N}_i &= \frac{l_z}{8}(1+\xi_i\xi)(1+\eta_i\eta)\nabla\zeta, \quad 8<=i<12  \tag{30}\\
\end{align*}$$

其中$l_i$为棱边边长，为自然坐标，$\nabla\xi=\frac{\partial\xi}{\partial x}=\frac{2}{l_x} \cdot\vec{i}$，$\nabla\eta=\frac{\partial\eta}{\partial y}=\frac{2}{l_y}\cdot\vec{j}$，$\nabla\zeta=\frac{\partial\zeta}{\partial\zeta}=\frac{2}{l_z}\cdot\vec{k}$为自然坐标的梯度。$\vec{i},\vec{j},\vec{k}$为$x,y,z$方向的单位矢量。$\xi_i,\eta_i,\zeta_i$为参数化点的自然坐标，即各棱边中点的自然坐标，具体取值如下：

|   i      | 0| 1| 2| 3| 4| 5| 6| 7| 8| 9|10|11|
|-         | -|- |- |- | -|- |- |- |- |- |- |- |
|$\xi_i$   | 0| 0| 0| 0|-1|-1| 1| 1|-1| 1|-1| 1|
|$\eta_i$  |-1| 1|-1| 1| 0| 0| 0| 0|-1|-1| 1| 1|
|$\zeta_i$ |-1|-1| 1| 1|-1| 1|-1| 1| 0| 0| 0| 0|
|$\mathbf{e}_i$  |$\vec{i}$|$\vec{i}$|$\vec{i}$|$\vec{i}$|$\vec{j}$|$\vec{j}$|$\vec{j}$|$\vec{j}$|$\vec{k}$|$\vec{k}$|$\vec{k}$|$\vec{k}$|

其中$\mathbf{e}_i$为各棱边方向上的单位矢量。公式28-30都是矢量函数，因为梯度项，如$\nabla\xi$会给函数带来方向，也可以利用标量函数$N_i$和单位矢量$\mathbf{e}_i$整合为：
$$\begin{align*}
N_i &= \frac{1}{4}(1+\xi_i\xi)(1+\eta_i\eta)(1+\zeta_i\zeta), & 0<=i<12, \tag{31-a}\\
\mathbf{N}_i &= N_i\mathbf{e}_i, & 0<=i<12, \tag{31-b}\\
N_i &= \frac{1}{4}(1+\eta_i\eta)(1+\zeta_i\zeta), & 0<=i<4, \tag{31-a-1}\\
N_i &= \frac{1}{4}(1+\xi_i\xi)(1+\zeta_i\zeta), & 4<=i<8, \tag{31-a-2}\\
N_i &= \frac{1}{4}(1+\xi_i\xi)(1+\eta_i\eta), & 8<=i<12, \tag{31-a-3}\\
\end{align*}$$

以矩阵视角观察公式21，$\mathbf{E}$大小$3\times 1$，$E_i$为大小$12\times 1$的矩阵。
因此，可以知道矩阵$\mathbf{N}$的大小为$3\times 12$，观察表格可以知道，每四个基函数够成$\mathbf{E}$的一个方向。
因此$\mathbf{E}$可以表示为：
$$\begin{align*}
\mathbf{E} &= \mathbf{N}\mathbf{E}_i
\tag{32-a}\\
\mathbf{E} &= \begin{bmatrix}
E_x&E_y&E_z
\end{bmatrix}^T 
\tag{32-b}\\
\mathbf{N} &= \begin{bmatrix}
N_0 & N_1 & N_2 & N_3 \\
&&&& N_4 & N_5 & N_6 & N_7 \\
&&&&&&&& N_8 & N_9 & N_{10} & N_{11}
\end{bmatrix} 
\tag{32-c}\\
\mathbf{E}_i &=
\begin{bmatrix}
E_0&E_1&E_2&E_3&E_4&E_5&E_6&E_7&E_8&E_9&E_{10}&E_{11}
\end{bmatrix}^T
\tag{32-d}\\
\end{align*}$$

计算公式32-c时候，既可以利用去掉单位矢量的标量形式的公式28-30，也可以利用公式31-a，两种方法计算结果相同。

### 伽辽金法
伽辽金选取测试函数为取单元形函数:$\mathbf{T} = \mathbf{N}$,
形成伽辽金加权余量法。
- 伽辽金的选择使得最后的方程不再是稠密矩阵；而是稀疏矩阵，因此伽辽金的这个方法很有意义
- 伽辽金的方法使得最后的矩阵是对称的！矩阵性质非常好
- 变成了对称正定稀疏矩阵

为了便于计算，这里取矩阵形式测试函数是$\mathbf{T} = \mathbf{N}$，

将公式21代入20，可以使用将积分方程参数化：

$$\begin{align*}
R = &\sum_{m=1}^M \int_{V^m} 
[ (\nabla\times \mathbf{N}^m \mathbf{E}_{si}^m)\cdot(\nabla\times\mathbf{T}^m) 
+j\omega\mu\sigma\mathbf{T}^m\cdot\mathbf{N}^m \mathbf{E}_{si}^m +j\omega\mu\sigma_s\mathbf{T}^m\cdot\mathbf{N}^m \mathbf{E}_{pi}^m ]dv =0 
\tag{32}\\
R = &\sum_{m=1}^M \int_{V^m} (\nabla\times \mathbf{N}^m \mathbf{E}_{si}^m)\cdot(\nabla\times\mathbf{T}^m) \quad dv
\tag{32-a}\\
&+ \sum_{m=1}^M \int_{V^m} j\omega\mu\sigma\mathbf{T}^m\cdot\mathbf{N}^m \mathbf{E}_{si}^m\quad dv 
\tag{32-b}\\
&+ \sum_{m=1}^M \int_{V^m} j\omega\mu\sigma_s\mathbf{T}^m\cdot\mathbf{N}^m \mathbf{E}_{pi}^m \quad dv 
\tag{32-c}\\
=&0\\
\end{align*}$$

其中$\mathbf{E}_{pi}^m,\mathbf{E}_{si}^m$分别为单元12条棱边中点上对应方向的一次电场和二次电场标量值够成的一维向量，
$\mathbf{N}^m = \mathbf{N}$为各个单元内的矢量基函数，$\mathbf{T}^m = \mathbf{N}^m$为测试函数。

注意到二元矢量运算符$\vec{r}_1\cdot\vec{r}_2 = \vec{r}_2\cdot\vec{r}_1$表示矢量内积，
其矩阵形式为$\mathbf{R}_1^T\mathbf{R}_2=\mathbf{R}_2^T\mathbf{R}_1$。
注意到$\mathbf{E}_{pi}^m,\mathbf{E}_{si}^m$ 为常量，不与旋度算子运算，不与积分算子运算，完全独立于其他算子，可以将其提取至积分号外。
将公式32转化为关于$\mathbf{E}_{pi}^m,\mathbf{E}_{si}^m$的纯矩阵形式：
$$\begin{align*}
\mathbf{R}  &=\sum_{m=1}^M [
            \mathbf{K}^m\mathbf{E}_{si}^m + j\omega\mu\sigma\mathbf{M}^m\mathbf{E}_{si}^m + j\omega\mu\sigma_s\mathbf{M}^m\mathbf{E}_{pi}^m 
]= 0
\tag{33}\\
\mathbf{K}^m &= \int_{V^m} (\nabla\times\mathbf{T}^m)^T(\nabla\times \mathbf{N}^m) \quad dv \tag{33-a}\\
\mathbf{M}^m &= \int_{V^m} (\mathbf{T}^m)^T\mathbf{N}^m \quad dv \tag{33-b}\\
\end{align*}$$
观察矩阵形式可以知道，公式33-a和33-b是大小为$12\times12$的矩阵积分，矩阵的微积分即是对矩阵元素的微积分，因此$\mathbf{K}^m,\mathbf{M}^m$对每个单元是大小为$12\times12$的矩阵，分别被称为刚度矩阵和质量矩阵。为啥？。$\mathbf{R}=0$对每个单元是大小为$12\times1$的列向量，$\mathbf{E}_{pi}^m,\mathbf{E}_{si}^m$是$12\times1$的列向量


### 矩阵的计算
公式33-b可以直接代入公式31进行积分计算。
为求解公式33-a, 我们需要对矩阵$\mathbf{N}^m=\mathbf{T}^m$求取旋度。
矩阵的旋度（见附录）可以被表示为矩阵形式：
而$\nabla\times$算子可以表示为：
$$\begin{align*}
\nabla\times = \begin{bmatrix}
0&-\frac{\partial}{\partial z}&\frac{\partial}{\partial y}\\\\
\frac{\partial}{\partial z}&0&-\frac{\partial}{\partial x}\\\\
-\frac{\partial}{\partial y}&\frac{\partial}{\partial x}&0
\end{bmatrix}
\tag{34}\\
\end{align*}$$
则，旋度算子$\nabla\times\mathbf{N}$可以表示为：
$$\begin{align*}
\nabla\times\mathbf{N}=
\begin{bmatrix}
&&& 
&-\frac{\partial }{\partial z} N_4
&-\frac{\partial }{\partial z} N_5
&-\frac{\partial }{\partial z} N_6
&-\frac{\partial }{\partial z} N_7
& \frac{\partial }{\partial y} N_8
& \frac{\partial }{\partial y} N_9
& \frac{\partial }{\partial y} N_{10}
& \frac{\partial }{\partial y} N_{11}
\\\\
  \frac{\partial }{\partial z} N_0
& \frac{\partial }{\partial z} N_1
& \frac{\partial }{\partial z} N_2
& \frac{\partial }{\partial z} N_3
&&&&
&-\frac{\partial }{\partial x} N_8
&-\frac{\partial }{\partial x} N_9
&-\frac{\partial }{\partial x} N_{10}
&-\frac{\partial }{\partial x} N_{11}
\\\\
 -\frac{\partial }{\partial y} N_0
&-\frac{\partial }{\partial y} N_1
&-\frac{\partial }{\partial y} N_2
&-\frac{\partial }{\partial y} N_3
& \frac{\partial }{\partial x} N_4
& \frac{\partial }{\partial x} N_5
& \frac{\partial }{\partial x} N_6
& \frac{\partial }{\partial x} N_7
&&&&
\end{bmatrix}
\tag{35}\\
\end{align*}$$
其中，$N_i$为$\xi,\eta, \zeta$的函数，旋度是对$x,y,z$求导，可见上式中有6类偏导数，分别是：
$$\begin{align*}
 \frac{\partial }{\partial z} N_i 
&= &\frac{1}{4}(1+\eta_i\eta)\zeta_i\cdot\frac{2}{l_z}, &\quad 0<=i<4\\
-\frac{\partial }{\partial y} N_i 
&= -&\frac{1}{4}(1+\zeta_i\zeta)\eta_i\cdot\frac{2}{l_y}, &\quad 0<=i<4\\
-\frac{\partial }{\partial z} N_i 
&= -&\frac{1}{4}(1+\xi_i\xi)\zeta_i\cdot\frac{2}{l_z}, &\quad 4<=i<8\\
\frac{\partial }{\partial x} N_i 
&= &\frac{1}{4}(1+\zeta_i\zeta)\xi_i\cdot\frac{2}{l_x}, &\quad 4<=i<8\\
\frac{\partial }{\partial y} N_i 
&= &\frac{1}{4}(1+\xi_i\xi)\eta_i\cdot\frac{2}{l_y}, &\quad 8<=i<12\\
-\frac{\partial }{\partial x} N_i 
&= -&\frac{1}{4}(1+\eta_i\eta)\xi_i\cdot\frac{2}{l_x}, &\quad 8<=i<12\\
\end{align*}$$
其中，$\eta_i,\zeta_i,\xi_i$为各个棱边中点$\eta,\zeta,\xi$的取值，代入表格

|   i      | 0| 1| 2| 3| 4| 5| 6| 7| 8| 9|10|11|
|-         | -|- |- |- | -|- |- |- |- |- |- |- |
|$\xi_i$   | 0| 0| 0| 0|-1|-1| 1| 1|-1| 1|-1| 1|
|$\eta_i$  |-1| 1|-1| 1| 0| 0| 0| 0|-1|-1| 1| 1|
|$\zeta_i$ |-1|-1| 1| 1|-1| 1|-1| 1| 0| 0| 0| 0|

则旋度算子$\nabla\times\mathbf{N}$可以表示为：
$$\begin{align*}
\nabla\times\mathbf{N}=
\frac{1}{2}
\begin{bmatrix}
&&&&
&+\frac{(1-\xi)}{l_z}
&-\frac{(1-\xi)}{l_z}
&+\frac{(1+\xi)}{l_z}
&-\frac{(1+\xi)}{l_z}
&-\frac{(1-\xi)}{l_y}
&-\frac{(1+\xi)}{l_y}
&+\frac{(1-\xi)}{l_y}
&+\frac{(1+\xi)}{l_y}
\\\\
&-\frac{(1-\eta)}{l_z}
&-\frac{(1+\eta)}{l_z}
&+\frac{(1-\eta)}{l_z}
&+\frac{(1+\eta)}{l_z}
&&&&
&+\frac{(1-\eta)}{l_x}
&-\frac{(1-\eta)}{l_x}
&+\frac{(1+\eta)}{l_x}
&-\frac{(1+\eta)}{l_x}
\\\\
&+\frac{(1-\zeta)}{l_y}
&-\frac{(1-\zeta)}{l_y}
&+\frac{(1+\zeta)}{l_y}
&-\frac{(1+\zeta)}{l_y}
&-\frac{(1-\zeta)}{l_x}
&-\frac{(1+\zeta)}{l_x}
&+\frac{(1-\zeta)}{l_x}
&+\frac{(1+\zeta)}{l_x}
&&&&
\end{bmatrix}
\\\\\tag{36}\\
\end{align*}$$
规律：首先看括号内部，从偏导数函数中可以看出：
- 都具有系数$\frac{1}{2}$。
- 每一行的括号内部的符号取值都取决于$\eta_i,\zeta_i,\xi_i$对应行的取值。
- 每一行括号外的符号都取决于$\eta_i,\zeta_i,\xi_i$对应列的另外一个行的取值与偏导数前的符号乘积。
- 括号外的符号，在矩阵的left, right_top, bottom,与$\eta_i,\zeta_i,\xi_i$对应列的另外一个行的取值相同。且，都为-，-，+，+。
- 括号外的符号，在矩阵的top, right, bottom_left,与$\eta_i,\zeta_i,\xi_i$对应列的另外一个行的取值相反。且，都为+，-，+，-。

公式33-a需要对$(\nabla\times\mathbf{T}^m)(\nabla\times\mathbf{N}^m)$的积分进行计算，
计算量比较大，但是矩阵的积分等于积分的矩阵，可以先积分后矩阵，
观察公式36，可以采用矩阵化简$(\nabla\times\mathbf{N}^m)$
$$\begin{align*}
(\nabla\times\mathbf{N})
&=\begin{bmatrix}
& \mathbf{B}_z & \mathbf{A}_y \\
\mathbf{A}_z & & \mathbf{B}_x \\
\mathbf{B}_y & \mathbf{A}_x &
\end{bmatrix}
\tag{37}
\\\\
(\nabla\times\mathbf{T}^m)^T(\nabla\times\mathbf{N}^m) &= 
\begin{bmatrix}
\mathbf{A}_z^T \mathbf{A}_z +\mathbf{B}_y^T \mathbf{B}_y & \mathbf{B}_y^T \mathbf{A}_x & \mathbf{A}_z^T \mathbf{B}_x \\
\mathbf{A}_x^T \mathbf{B}_y & \mathbf{A}_x^T \mathbf{A}_x +\mathbf{B}_z^T \mathbf{B}_z & \mathbf{B}_z^T \mathbf{A}_y \\
\mathbf{B}_x^T \mathbf{A}_z & \mathbf{A}_y^T \mathbf{B}_z & \mathbf{A}_y^T \mathbf{A}_y +\mathbf{B}_x^T \mathbf{B}_x
\end{bmatrix}
\tag{38}\\
\end{align*}$$

现在需要具体计算各个矩阵的元素，首先各个矩阵中的函数$N_i$是$\eta,\zeta,\xi$的函数，原积分公式是对$x,y,z$的，所以，需要进行坐标系转化。
因为体积微元
$$dv = dx dy dz = \frac{l_x l_y l_z}{8} d\xi d\eta d\zeta, \tag{39}$$
原积分转化为：
$$\begin{align*}
\mathbf{K}^m &= \frac{l_x l_y l_z}{8} \int_{-1}^1\int_{-1}^1\int_{-1}^1 (\nabla\times\mathbf{T}^m)^T(\nabla\times \mathbf{N}^m) \quad d\xi d\eta d\zeta \tag{40-a}\\
\mathbf{M}^m &= \frac{l_x l_y l_z}{8} \int_{-1}^1\int_{-1}^1\int_{-1}^1 (\mathbf{T}^m)^T\mathbf{N}^m \quad d\xi d\eta d\zeta \tag{40-b}\\
\end{align*}$$
观察公式36，37，38， 可以发现:
- 矩阵$\mathbf{A}_y,\mathbf{A}_z,\mathbf{A}_x$中的函数高度相似，区别仅在自变量和分母的棱边长度。
- 积分公式中40-a 中，可以看到，积分区间分别对于$\xi,\eta,\zeta$都进行了一次积分。这意味着他们的积分结果相同
令$\mathbf{A} = l_x^2\mathbf{A}_x^T\mathbf{A}_x =l_y^2\mathbf{A}_y^T\mathbf{A}_y = l_z^2\mathbf{A}_z^T\mathbf{A}_z$。
公式38积分中只涉及到同类项，因此，可以以一个矩阵存储其的积分结果，有:
$$\begin{align*}
\mathbf{A} &=
l_z^2\cdot\frac{l_x l_y l_z}{8}\cdot\frac{1}{4 l_z^2} \int_{-1}^1\int_{-1}^1\int_{-1}^1 \mathbf{A}_z^T\mathbf{A}_z \quad d\xi d\eta d\zeta
=l_z^2\cdot\frac{l_x l_y l_z}{8}\cdot\frac{1}{4 l_z^2} \cdot 4 \int_{-1}^1 \mathbf{A}_z^T\mathbf{A}_z \quad d\eta 
\tag{41}
\\\\
\end{align*}$$
注意，$\mathbf{A}_z$虽然长度为4，但是只包含两个值：$\mathbf{A}_z=\frac{1}{2 l_z}[-a, -b, a, b], a= (1-\eta), b={1+\eta}$,
计算积分只需要计算出$[a^2, b^2, ab]$的积分$\frac{4}{3}[2,2,1]$，然后添加符号即可，而注意到矩阵$\mathbf{A}_y^T\mathbf{A}$,矩阵乘法前矩阵控制行，后矩阵控制列，因此，可以知道
$$\begin{align*}
\mathbf{A} &=
\frac{l_x l_y l_z}{8}\int_{-1}^1
\begin{bmatrix}
aa &ab &-aa &-ab\\
ba &bb &-ba &-bb \\
-aa &-ab &aa &ab \\
-ba &-bb &ba &bb \\
\end{bmatrix}
d\eta
=\frac{l_x l_y l_z}{6}\begin{bmatrix}
2 &1 &-2 &-1\\
1 &2 &-1 &-2 \\
-2 &-1 &2 &1 \\
-1 &-2 &1 &2 \\
\end{bmatrix}
\tag{42}
\\\\\end{align*}$$
同理，$\mathbf{B}_z,\mathbf{B}_x,\mathbf{B}_y$ 中的函数高度相似，区别仅在自变量和棱长。
令$\mathbf{B} = l_x^2\mathbf{B}_x^T\mathbf{B}_x =l_y^2\mathbf{B}_y^T\mathbf{A}_y = l_z^2\mathbf{B}_z^T\mathbf{B}_z$。
同理，$l_x \mathbf{B}_x = [a, -a, b, -b], a=1-\eta, b=1+\eta$，$aa,bb,ab$在$[-1,1]$范围的积分结果为$\frac{4}{3}[2,2,1]$
$$\begin{align*}
\mathbf{B} &=
\frac{l_x l_y l_z}{8}\int_{-1}^1
\begin{bmatrix}
aa &-aa &ab &-ab\\
-aa &aa &-ab &ab \\
ba &-ba &bb &-bb \\
-ba &ba &-bb &bb \\
\end{bmatrix}
d\eta
=\frac{l_x l_y l_z}{6}\begin{bmatrix}
2 &-2 &1 &-1\\
-2 &2 &-1 &1 \\
1 &-1 &2 &-2 \\
-1 &1 &-2 &2 \\
\end{bmatrix}
\tag{43}\\
\end{align*}$$
接下来，观察公式38中的$\mathbf{A}和\mathbf{B}$两类矩阵交叉乘积项目,可以看到,
- $\mathbf{A}$和$\mathbf{B}$的自变量相同，因此，相比$\mathbf{A}和\mathbf{B}$单独计算，处理完全一样。
令$\mathbf{C} = l_x l_y \mathbf{A}_x^T\mathbf{B}_y = l_y l_z  \mathbf{A}_y^T\mathbf{B}_z = l_z l_x  \mathbf{A}_z^T\mathbf{B}_x$。
- 则矩阵$l_z \mathbf{A}_z = [-a, -b, a, b]$, 只包含两类值$a=1-\eta, b=1+\eta$，
- 同理，$l_x \mathbf{B}_x = [a, -a, b, -b]$, 只包含两类值$a=1-\eta, b=1+\eta$，
- 因此，积分区间为$[-1,1]$，他们乘积只有三类值$aa,bb,ab$，积分结果为$\frac{4}{3}[2,2,1]$。
$$\begin{align*}
\mathbf{C} &=
l_x l_y \cdot\frac{l_x l_y l_z}{8}\cdot\frac{1}{2 l_x}\cdot\frac{1}{2 l_y} \int_{-1}^1\int_{-1}^1\int_{-1}^1 \mathbf{A}_x^T\mathbf{B}_y \quad d\xi d\eta d\zeta
=l_x l_y \cdot\frac{l_x l_y l_z}{8}\cdot\frac{1}{2 l_x}\cdot\frac{1}{2 l_y} \cdot 4 \int_{-1}^1 \mathbf{A}_x^T\mathbf{B}_y \quad d\eta 
\tag{41}\\
\end{align*}$$
$$\begin{align*}
\mathbf{C} &=
\frac{l_x l_y l_z}{8}
\int_{-1}^1
\begin{bmatrix}
-aa &aa &-ab &ab \\
-ba &ba &-bb &bb \\
aa &-aa &ab &-ab\\
ba &-ba &bb &-bb \\
\end{bmatrix} d\eta
=\frac{l_x l_y l_z}{6}\begin{bmatrix}
-2 &2 &-1 &1 \\
-1 &1 &-2 &2 \\
2 &-2 &1 &-1\\
1 &-1 &2 &-2 \\
\end{bmatrix}
\tag{43}\\
\end{align*}$$
把$\mathbf{A},\mathbf{B},\mathbf{C}$重新整理去掉棱边长度项，可以得到刚度矩阵$\mathbf{K}^m$的计算公式:
$$\begin{align*}
\mathbf{K}^m =
\frac{l_x l_y l_z}{6}
\begin{bmatrix}
\dfrac{1}{l_z^2}\mathbf{A} +\dfrac{1}{l_y^2}\mathbf{B} & \dfrac{1}{l_y l_x}\mathbf{C}^T & \dfrac{1}{l_z l_x}\mathbf{C} \\\\\\
\dfrac{1}{l_x l_y}\mathbf{C} & \dfrac{1}{l_x^2}\mathbf{A} +\dfrac{1}{l_z^2}\mathbf{B} & \dfrac{1}{l_z l_y}\mathbf{C}^T \\\\\\
\dfrac{1}{l_x l_z}\mathbf{C}^T & \dfrac{1}{l_y l_z}\mathbf{C} & \dfrac{1}{l_y^2}\mathbf{A} +\dfrac{1}{l_x^2}\mathbf{B} 
\end{bmatrix}
\tag{44-a}\\\\
\mathbf{A} =
\begin{bmatrix}
2 &1 &-2 &-1\\
1 &2 &-1 &-2 \\
-2 &-1 &2 &1 \\
-1 &-2 &1 &2 \\
\end{bmatrix},
\mathbf{B} =
\begin{bmatrix}
2 &-2 &1 &-1\\
-2 &2 &-1 &1 \\
1 &-1 &2 &-2 \\
-1 &1 &-2 &2 \\
\end{bmatrix},
\mathbf{C} =
\begin{bmatrix}
-2 &2 &-1 &1 \\
-1 &1 &-2 &2 \\
2 &-2 &1 &-1\\
1 &-1 &2 &-2 \\
\end{bmatrix},
\tag{44-b}\\
\end{align*}$$

对于刚度矩阵$\mathbf{M}^m$，直接把矢量基函数矩阵代入即可。
令$\mathbf{X} = [N_0 N_1 N_2 N_3], \mathbf{Y} =[N_4 N_5 N_6 N_7], \mathbf{Z} =[N_8 N_9 N_{10} N_{11}]$,
则有
$$\begin{align*}
\mathbf{M}^m &=
\frac{l_x l_y l_z}{8}
\int_{-1}^1\int_{-1}^1\int_{-1}^1
\begin{bmatrix}
\mathbf{X}^T\mathbf{X} &  &  \\\\
 & \mathbf{Y}^T \mathbf{Y} &  \\\\
 & & \mathbf{Z}^T\mathbf{Z}
\end{bmatrix}
d\xi d\eta d\zeta
\tag{45}\\
\end{align*}$$
观察公式31的矢量形函数，可以看到，$\mathbf{X},\mathbf{Y},\mathbf{Z}$中的函数高度相似，区别仅在自变量。
结合$\xi_i,\eta_i,\zeta_i$的取值，当进行三重体积积分时，他们将产生相同的结果。
即$\mathbf{X}=\mathbf{Y}=\mathbf{Z}$,
对于矩阵$\mathbf{X}^T\mathbf{X}$,
其每个元素都只有4个组成部分$\dfrac{1}{16}(1+\eta_i\eta)(1+\eta_j\eta) (1+\zeta_i\zeta)(1+\zeta_j\zeta)$,
其中$(1+\eta_i\eta)(1+\eta_j\eta) = 1+(\eta_i+\eta_j)\eta + \eta_i\eta_j\eta^2$的积分取值只有两类：
$\eta_i=\eta_j$, 积分为$a=\dfrac{4}{3}\cdot 2$; $\eta_i\neq\eta_j$, 积分为$b=\dfrac{4}{3}\cdot 1$。
对于$\zeta$的函数同理。因此
$$\begin{align*}
\mathbf{X}^T\mathbf{X} &=
\frac{l_x l_y l_z}{8}\cdot2\cdot
\dfrac{1}{16}
\int_{-1}^1\int_{-1}^1
\begin{bmatrix}
aa &ba &ab &bb \\
ba &aa &bb &ab \\
ab &bb &aa &ba \\
bb &ab &ba &aa \\
\end{bmatrix}
d\eta d\zeta
=\frac{l_x l_y l_z}{8}\cdot2\cdot\dfrac{1}{16}\cdot\frac{16}{9}
\begin{bmatrix}
4 &2 &2 &1 \\
2 &4 &1 &2 \\
2 &1 &4 &2 \\
1 &2 &2 &4 \\
\end{bmatrix}
\tag{46}\\
\end{align*}$$
整理，可得：
$$\begin{align*}
\mathbf{M}^m &=
\frac{l_x l_y l_z}{36}
\cdot
\begin{bmatrix}
\mathbf{X} &  &  \\
 & \mathbf{Y} &  \\
 & & \mathbf{Z}
\end{bmatrix}
\tag{47-a}  \\\\
\mathbf{X} =\mathbf{Y}=\mathbf{Z}&=
\begin{bmatrix}
4 &2 &2 &1 \\
2 &4 &1 &2 \\
2 &1 &4 &2 \\
1 &2 &2 &4 \\
\end{bmatrix}
\tag{47-b}\\
\end{align*}$$

根据公式44和公式47，遍历全部单元，组装系统矩阵，可以求解公式33中的线性方程组。
$$
\mathbf{A}\mathbf{E}_s = \mathbf{B} \tag{48}
$$
其中$\mathbf{A} = \mathbf{K} + j\omega\mu\sigma\mathbf{M},\mathbf{B}= -j\omega\mu\sigma_s\mathbf{M}$。
求解线性方程组，可以得到$\mathbf{E}_s$。进一步的，使用电磁场公式可以得到磁感应强度$\mathbf{H}_s$。
$$
\mathbf{H}_s = -\frac{1}{j\omega\mu}\nabla\times\mathbf{E}_s 
= -\frac{1}{j\omega\mu}(\nabla\times\mathbf{N})\mathbf{E}_{si}\tag{49}
$$
代入公式36求解$\nabla\times\mathbf{N}$即可得到$\mathbf{H}_s$。

### 八叉树刚度矩阵和质量矩阵

前述推导中，我们得到了单元刚度矩阵$\mathbf{K}^m$和质量矩阵$\mathbf{M}^m$。
他们的大小都是$12\times12$,这与单元的棱边数量有关，对于6面体单元，棱边数量为12。
然而，随着某些单元的细化，八叉树节点的某些棱边可能被拆分成多个棱边，因此，八叉树单元的刚度矩阵和质量矩阵的大小可能大于12。

对于平衡八叉树，相邻单元直接不存在深度差距超过1的单元，因此，八叉树每个单元的棱边最多被拆分成为4份。
<center><figure>
    <img src="docs/OctEdge.png" alt="相邻单元示意图" width="600" height="340" title="相邻单元示意图">
    <!-- <center><img src="E:\Documents\Auther_JintaiPhD\code\VFEM\OctEdge.png" alt="单元编号示意图" width="300" height="300"></center> -->
    <figcaption>图2. 相邻单元示意图。左图为单元细分后的棱边编号。右侧为部分细分情形示意图：其中右侧大的黑色单元为研究目标单元，其中上方蓝色对角相邻单元将给目标单元带来数量为1-4的细分。而左侧的相邻单元则可能带来棱边的1-2的细分或者面上棱边的引入</figcaption>
</figure></center> 

#### 面上额外棱边的加入
随着八叉树网格的剖分，单元深度不同的相邻单元，必定会存在中心的额外边，如图2右图中红色和绿色棱边所示。

从前述有限元形函数可知，单元内的场完全由12条棱边上的场值以及形函数插值获得，因此，面上的棱边似乎不是本单元必要的。

然而在大型方程组求解过程中，这些面的棱边上的场值，相比其他棱边来说，仅仅作为两个单元的外棱边12条之一，相比其他棱边，缺乏约束，因此需要额外加入一些约束来保证其数值稳定性。

因此，为了引入这些面上邻边到单元的形函数中，我们做以下约束：面中心的棱边，等于其两侧棱边的平均值。参考图2中编号，可以得到：
$$
\begin{align*}
E_{40} &= 0.5E_{16}+0.5E_{20}, \tag{50-a}\\\\
E_{41} &= 0.5E_{17}+0.5E_{21}, \tag{50-b}\\\\
E_{40,41} &= 0.5E_{16,17}+0.5E_{20,21}, \tag{50-c}\\\\
E_{16,17} &= 2E_{40,41}-E_{20,21}, \tag{50-d}\\\\
E_{20,21} &= 2E_{40,41}-E_{16,17}, \tag{50-d}\\\\
E_{i,j} &= \begin{bmatrix}0.5&0.5\end{bmatrix} \begin{bmatrix}E_{i}\\E_{j}\end{bmatrix}, \tag{50-d}\\\\
\end{align*}
$$
其中，$E_{i,j}$代表由$E_i$，$E_j$组合延长的棱边上中心的场值。

**这个约束的施加有两种方式，1是施加给小单元，1是施加给大单元，这里我们仅将约束施加给大单元，给这个大单元带来一个额外的棱边**
下表提供了图2所示网格编号下，12条外棱边的约束
大单元的每个棱边，属于这个单元的两个面，两个面都可能与非同深度小单元相邻，根据上诉的约束，可以分三类：
$$\begin{align*}
E_i &= \begin{cases}
[E_i], E_i棱边邻接的两个面均没有面上的棱边,\\\\
\begin{bmatrix}0 & -1 & 2\end{bmatrix} \begin{bmatrix} E_i & E_j & E_{add1}\end{bmatrix}^T, E_i棱边邻接一个面, \\\\
\begin{bmatrix}0 & -0.5 & -0.5 & 1 &1\end{bmatrix} \begin{bmatrix} E_i & E_j &E_k & E_{add1} &E_{add2}\end{bmatrix}^T, E_i棱边邻接两个面,
\end{cases}
\tag{51-a}\\\\
E_{add1} &= \begin{bmatrix}0.5 &0.5\end{bmatrix} \begin{bmatrix} E_i & E_j \end{bmatrix}^T, \tag{51-b}\\\\
E_{add2} &= \begin{bmatrix}0.5 &0.5\end{bmatrix} \begin{bmatrix} E_i & E_k \end{bmatrix}^T, \tag{51-c}\\\\
\end{align*}
$$
其中$E_j,E_k$为单元原本的12条棱边，他们分别与$E_i$都在同一个面上，$E_{add1},E_{add2}$为额外加入的面中心的棱边。

以矩阵变换形式构造棱边加入带来的约束矩阵：
$$\begin{align*}
\mathbf{E} &= \mathbf{F}\mathbf{E}_f, \tag{52-a}\\\\
\mathbf{F} &= \begin{bmatrix}
\mathbf{F}_0 \\ \mathbf{F}_1 \\ \vdots \\ \mathbf{F}_{11}\\
\end{bmatrix}_{12\times(12+n)}, \tag{52-b}\\\\
\mathbf{E}_f &=\begin{bmatrix}
\mathbf{E}_0 \\ \mathbf{E}_1 \\ \vdots \\ \mathbf{E}_{11} \\ \mathbf{E}_{add1} \\ \vdots \\ \mathbf{E}_{addn} \\
\end{bmatrix}_{(12+n)\times 1}, \tag{52-c}\\\\
\end{align*}
$$
其中$\mathbf{E}$为原始棱边上的标量场值，$\mathbf{E}_f$为额外加入的棱边上后全部的标量场值。$\mathbf{F}_i$的计算遵循公式$51-a$：

#### 外棱边的细分
图2可以看到，虽然与单元直接相邻的单元深度最多相差1，但是单元对角的单元（蓝色单元）可以达到深度差异2。这种情况符合平衡树条件，但在三维情况，他们相邻的边将可能被额外细分至4条。
因此，每个单元的每一个棱边可能有三种情况：
- 1条（不细分，相邻单元全是同级）。
- 2条（1次细分）。
- 3条（1次细分后，其中一个单元再次细分），仅对角的单元可存在两级的深度差异。
- 4条（1次细分后，两个单元都再次细分），仅对角的单元可存在两级的深度差异。
棱边被拆分成了4份，因此单元1的刚度矩阵和质量矩阵的大小为$16\times16$。
极限情况下，单一单元的刚度矩阵和质量矩阵的大小为$48\times48$。

当单元不再是12条棱边，需要将刚度矩阵$\mathbf{K}$和质量矩阵$\mathbf{M}$进行变换。
这里我们假设，对于一个被拆分的单元，其棱边上的标量场值可以被表示为
$$
\begin{bmatrix}E_0\end{bmatrix}=
\begin{bmatrix}0.5& 0.5\end{bmatrix}
\begin{bmatrix}E_{00}\\E_{01}\\\end{bmatrix}=
\begin{bmatrix}0.25& 0.25 & 0.5\end{bmatrix}
\begin{bmatrix}E_{000}\\ E_{001} \\ E_{01}\end{bmatrix}
$$
此处下标表示为深度和编号的混合，以mortonCode表示，下标中每一位代表对应深度编号，例如$E_{001}$表示深度0编号0，深度1编号0，深度2编号1的标量场值，即$E_0$对应的棱边细分后第一个子节点，继续细分后的第二个子节点。
在以二叉树实现的棱边数据结构中，这个实现极其容易：
```pseudo
def getEi():
    if self.isLeaf:
        return self.E
    else:
        return 0.5*(self.left.getEi()+self.right.getEi())
```
类似于递归算法，利用矩阵的子矩阵，公式50中的矩阵计算也可以嵌套到任意细分（不考虑精度问题，精度由网格剖分质量控制）。
考虑从细分棱边到原始棱边的变换D，
$$\begin{align*}
D: \mathbf{E}_d=(E_0,E_1,...E_{11},...,E_n-1,...E_{n+m-1}) \mapsto \mathbf{E}_f=(E_0,E_1,...E_{11},...,E_{n-1})\\
\end{align*}$$
其中下标$d$表示细分棱边，$n-1$表示棱边数量。这里仅仅以一次细分（棱边总数+1）为例，对于多次细分，可以递归实现。以矩阵形式表示可以得到变换$D$：
$$
\begin{align*}
\mathbf{E}_f = \mathbf{D}\mathbf{E}_d
\end{align*}
$$
其中$\mathbf{E}_f$是原始棱边上的标量场值,包括12条外部棱边已经可能存在的n条面上的棱边，$\mathbf{E}_d$是细分棱边上的标量场值。$\mathbf{D}$：
$$
\begin{align*}
\mathbf{D} = 
\begin{bmatrix}
1 &&&&&&&\\
&\ddots &&&&&&&\\
& &1&&&&&&\\
&&&&0.5&0.5 &&&\\
&&&&&&1 &&\\
&&&&&&&\ddots  &\\
&&&&&&&&&1\\
\end{bmatrix}_{(12+n) \times (12+n+m)}
&= \begin{bmatrix}
\mathbf{I} &&\\
&\mathbf{D}_i&\\
&&\mathbf{I}
\end{bmatrix}_{(12+n) \times (12+n+m)}
\end{align*}
$$
其中，$\mathbf{I}$是单位矩阵，$\mathbf{D}_i$是第$i$个棱边的变换矩阵的矩阵，根据该棱边细分的程度，有5类取值：
$$
\begin{align*}
\mathbf{D}_i = \begin{cases}
\begin{bmatrix}
1
\end{bmatrix}_{1 \times 1}, 不进行变换\\\\
\begin{bmatrix}
0.5&0.5
\end{bmatrix}_{1 \times 2}，细分1次\\\\
\begin{bmatrix}
0.25&0.25&0.5
\end{bmatrix}_{1\times 3}，细分1次，坐标偏小的子棱边再细分1次\\\\
\begin{bmatrix}
0.5&0.25&0.25
\end{bmatrix}_{1 \times 3}，细分1次，坐标偏大的子棱边再细分1次\\\\
\begin{bmatrix}
0.25&0.25&0.25&0.25
\end{bmatrix}_{1\times 4}，细分2次
\end{cases}
\tag{53}\\
\end{align*}
$$



现在，以矩阵形式来表示任意数量棱边的变换。
以矩阵形式表示,对于任意棱边数量的任意的一个变换，会使得棱边总数从
可以得到变换$T$：
$$
\begin{align*}
\mathbf{E}_f &= \mathbf{T}\mathbf{E}_d\tag{54-a}\\\\
\mathbf{E} &= \begin{bmatrix}E_0&E_1&...&E_{11}\end{bmatrix}^T\tag{54-b}\\\\
\mathbf{E}_d &= \begin{bmatrix}E_0&E_1&...&E_{11}&...&E_n\end{bmatrix}^T\tag{54-c}\\\\
\mathbf{T} &= \begin{bmatrix}
\mathbf{T}_0 &&&&\\
&\mathbf{T}_1 &&&\\
&&\ddots &&\\
&&&\mathbf{T}_{10} &\\
&&&&\mathbf{T}_{11} \\
\end{bmatrix}_{12 \times n}\tag{54-d}\\
\end{align*}
$$

结合前述的两种约束，可以得到最终的变换：
$$
\begin{align*}
\mathbf{E} &= \mathbf{F}\mathbf{E}_f =\mathbf{F}\mathbf{T}\mathbf{E}_d \tag{55-a}\\\
\end{align*}
$$

#### 矩阵计算
在有限元的计算中，我们需要求解的是$\mathbf{E}_d$。
为了得到对称正定的大型线性方程组，需要对称正定的刚度矩阵$\mathbf{K}$和质量矩阵$\mathbf{M}$。
因此不要将变换矩阵作用在系统矩阵中，而是将变换矩阵作用在形函数矩阵上。
公式32中的$\mathbf{N}$，得到变换后的形函数矩阵，作用在公式36中，得到变换后的形函数旋度矩阵。
因为变换矩阵是常数，不会影响形函数矩阵和形函数旋度矩阵的计算。
重新计算刚度矩阵$\mathbf{K}$和质量矩阵$\mathbf{M}$
$$\begin{align*}
\mathbf{R}  &=\sum_{m=1}^M [
            \mathbf{K}_d^m\mathbf{E}_{sid}^m + j\omega\mu\sigma\mathbf{M}_d^m\mathbf{E}_{sid}^m + j\omega\mu\sigma_s\mathbf{M}_d^m\mathbf{E}_{pid}^m ]= 0, \tag{56-a}\\
\mathbf{K}_d^m &= \int_{V^m} (\nabla\times\mathbf{Q}_d^m)^T(\nabla\times \mathbf{N}_d^m) \quad dv, \tag{56-b}\\
\mathbf{M}_d^m &= \int_{V^m} (\mathbf{Q}_d^m)^T\mathbf{N}_d^m \quad dv, \tag{56-c}\\
\mathbf{Q}_d^m &= \mathbf{N}_d^m = \mathbf{N}^m\mathbf{F}^m\mathbf{T}^m, \tag{56 -c}\\
\end{align*}$$
其中：
- $\mathbf{R}$代表加权余量法的残差
- $\mathbf{K}_d^m$ 和 $\mathbf{M}_d^m$ 是单元刚度矩阵和质量矩阵，上标$m$代表单元，每个单元的形函数和刚度矩阵可能不同，所以需要标注；下标$d$代表细分棱边；
- $\mathbf{E}_{sid}^m$和$\mathbf{E}_{pid}^m$分别代表单元细分棱边对应矢量方向的二次电场和一次电场的场标量值，下标$s$代表二次场，下标$p$代表一次场，下标$i$代表标量值，下标$d$代表细分棱边；
- $\mathbf{Q}_d^m,\mathbf{N}_d^m,\mathbf{T}^m$分别代表单元细分棱边上的测试函数矩阵，形函数矩阵，和变换矩阵，每个单元不一样。

因为变换矩阵是常数，不会影响刚度矩阵和质量矩阵的计算。所以可以从原刚度矩阵（公式44）和质量矩阵（公式47）中直接得到变换后的刚度矩阵：
$$\begin{align*}
\mathbf{K}_d^m &= (\mathbf{T}^m)^T(\mathbf{F}^m)^T\mathbf{K}_d^m\mathbf{F}^m\mathbf{T}^m, \tag{57-a}\\\\
\mathbf{M}_d^m &= (\mathbf{T}^m)^T(\mathbf{F}^m)^T\mathbf{M}_d^m\mathbf{F}^m\mathbf{T}^m, \tag{57-b}\\
\end{align*}$$




### Apendix-A 旋度算子的矩阵形式
为求解公式33-a, 我们需要对矩阵$\mathbf{N}^m=\mathbf{T}^m$求取旋度。我们知道，**直角坐标系**中矢量可以被表示为矩阵形式：
$$\begin{align*}
\mathbf{A} = \begin{bmatrix}A_x &A_y&A_z\end{bmatrix}^T = \vec{e}_x A_x+\vec{e}_y A_y+\vec{e}_z A_z \tag{A-1}\\
\end{align*}$$
而$\nabla$算子：
$$\begin{align*}
\nabla = \begin{bmatrix}
\frac{\partial}{\partial x} & \frac{\partial}{\partial y} & \frac{\partial}{\partial z}
\end{bmatrix}^T
\tag{A-2}\\
\end{align*}$$
而$\nabla\times$算子：
$$\begin{align*}
\nabla\times = \begin{bmatrix}
0&-\frac{\partial}{\partial z}&\frac{\partial}{\partial y}\\
\frac{\partial}{\partial z}&0&-\frac{\partial}{\partial x}\\
-\frac{\partial}{\partial y}&\frac{\partial}{\partial x}&0
\end{bmatrix}
\tag{A-3}\\
\end{align*}$$
因此，旋度算子$\nabla\times$对矩阵$\mathbf{A}$的运算可以表示为：
$$\begin{align*}
\nabla\times\mathbf{A} = \begin{bmatrix}
0&-\frac{\partial}{\partial z}&\frac{\partial}{\partial y}\\
\frac{\partial}{\partial z}&0&-\frac{\partial}{\partial x}\\
-\frac{\partial}{\partial y}&\frac{\partial}{\partial x}&0
\end{bmatrix} \begin{bmatrix}A_x \\ A_y \\ A_z \end{bmatrix}
\tag{A-4}\\
\end{align*}$$

在其他坐标系中 $(e_1,e_2,e_3)$(如球坐标系，柱坐标系等)，需要引入Lame系数
$$\begin{align*}
\nabla\cdot\mathbf{A} =
\begin{bmatrix}
H_{\xi_1} & 0 & 0\\
0 &H_{\xi_2} &0 \\
0 &0 &H_{\xi_2}
\end{bmatrix}
\begin{bmatrix}
\frac{\partial}{\partial x} \\ \frac{\partial}{\partial y} \\ \frac{\partial}{\partial z}
\end{bmatrix}
\begin{bmatrix}
H_{\xi_2}H_{\xi_3} & 0 & 0\\
0 &H_{\xi_1}H_{\xi_3} &0 \\
0 &0 &H_{\xi_1}H_{\xi_2}
\end{bmatrix}
\begin{bmatrix}A_x \\ A_y \\ A_z \end{bmatrix}
\tag{A-5}\\
\nabla\times\mathbf{A} =
\begin{bmatrix}
H_{\xi_1} & 0 & 0\\
0 &H_{\xi_2} &0 \\
0 &0 &H_{\xi_2}
\end{bmatrix}
\begin{bmatrix}
0&-\frac{\partial}{\partial z}&\frac{\partial}{\partial y}\\
\frac{\partial}{\partial z}&0&-\frac{\partial}{\partial x}\\
-\frac{\partial}{\partial y}&\frac{\partial}{\partial x}&0
\end{bmatrix}
\begin{bmatrix}
H_{\xi_1} & 0 & 0\\
0 &H_{\xi_2} &0 \\
0 &0 &H_{\xi_2}
\end{bmatrix}
\begin{bmatrix}A_x \\ A_y \\ A_z \end{bmatrix}
\tag{A-6}\\
\end{align*}$$

## Appendix-B 麦克斯韦方程组
### 电荷守恒定律
$$\oint_S \mathbf{J} \cdot d\vec{S} =  -\frac{\partial q}{\partial t}\\
\nabla\cdot\mathbf{J} = -\frac{\partial\rho}{\partial t}$$
电荷守恒定律：穿过闭合曲面的电流等于闭合曲面内电荷随时间变化率的相反值。
为什么是变化率，因为电流是单位时间内通过截面的电量$I=\dfrac{dq}{dt}$。为什么是相反值，因为定义$\mathbf{J}$的正向是指向流出闭合曲面的方向，所以当电荷减少时，电流为正，电荷增加时，电流为负。

### 高斯定理
参考 [https://zhuanlan.zhihu.com/p/123835582]
$$
\begin{align*}
\oint_S \vec{E} \cdot d\vec{S} = \dfrac{Q}{\epsilon}, \\\\
\nabla\cdot\mathbf{E} = \frac{\rho}{\epsilon}, \\\\
\Phi = \int_S \vec{E} \cdot d\vec{S}
\end{align*}
$$
高斯定理：穿过闭合曲面的电场通量$\Phi = \oint_S \vec{E} \cdot d\vec{S}$等于闭合曲面内电荷。高斯定理说明，穿过闭合曲面的电通量必有来源，即闭合曲面内有电荷分布。若是闭合曲面内没有电荷分布，则电通量为0，这意味着传入该空间的电通量，也必定穿出。
- 电荷$Q$单位是库仑（C），
- 电场通量$\Phi$的单位是$N\cdot C^{-1} \cdot m^2$。
- 真空介电常数$\epsilon_0 = 8.854187817\times10^{-12} F/m =8.854187817\times10^{-12} C^2 \cdot N^{-1} \cdot m^{-2}$，$F =C^2 \cdot N^{-1} \cdot m^{-1}$是法拉第（F）。
- 电位移矢量$\vec{D} = \epsilon \vec{E}$，电位移的单位是$C\cdot m^{-2}$。
- 电场$\mathbf{E}$单位是伏特/米（$V\cdot m^{-1}$）或者牛顿/库伦（$N\cdot C^{-1}$）。
- 电流$I$单位是安培（A），$1A = 1C/s$。
- 电荷密度$\rho$单位是库仑/立方米（$C/m^3$）。
- 电流密度$\mathbf{J}$单位是安培/平方米（$A/m^2$）。
- 电阻单位欧姆（$\Omega$），$1\Omega = 1V\cdot A^{-1}$。电导是电阻的倒数，单位是西门子（S），$1S = 1A\cdot V^{-1}$。
- 电导率$\sigma$单位是西门子/米（$S/m = A\cdot V^{-1}\cdot m^{-1}$）。
- 电阻率$\rho$单位是欧姆·米（$\Omega\cdot m = V\cdot A\cdot m$）。

证明：
根据库仑定律可知静止点电荷激发电场的表达式：$\vec{E} =\dfrac{Q\cdot\vec{r}}{4\pi\epsilon_0 r^3}$.

现在想象一个闭合曲面$\vec{S}$，$d\vec{S}$为曲面上的定向面元，每个面元都垂直于曲面指向外面。此时通过$d\vec{S}$
的面元的通量就是$\vec{E} \cdot d\vec{S} = E cos\theta dS =\dfrac{Q}{4\pi\epsilon_0 r^2}cos\theta dS$。

因为$\frac{dS}{r^2}$就是面元对点电荷$Q$张开的立体角元$d\Omega$。
所以整个曲面$S$的通量就是闭合积分$\oint_S \vec{E} \cdot d\vec{S} = \dfrac{Q}{4\pi\epsilon_0} \oint_S d\Omega =  \dfrac{Q}{\epsilon_0}$，这里用到了闭合曲面的立体角积分为$4\pi$。

现在就得到了高斯定理的积分形式$\oint_S \vec{E} \cdot d\vec{S} =  \dfrac{Q}{\epsilon_0}$，容易得到，当电荷分布在空间中的电荷密度为$\rho$的时候，高斯定律可以变成$\oint_S \vec{E} \cdot d\vec{S} =  \frac{1}{\epsilon_0} \oint_V \rho dV$。

现在将体积$V$缩小并趋于零，并且由散度的定义$\nabla \cdot \mathbf{\vec{E}} = \lim_{V\rightarrow 0} \dfrac{1}{V} \oint_S \vec{E} \cdot d\vec{S}$，高斯定律可以写成微分形式$\nabla \cdot \mathbf{\vec{E}} = \dfrac{\rho}{\epsilon}$。

### 磁通连续性原理（高斯磁定理）
$$
\oint_S \mathbf{B} \cdot d\vec{S} = 0\\
\nabla\cdot\mathbf{B} = 0
$$
磁场的高斯定理说明，磁场是无源场，穿入穿出闭合曲面的磁场通量相等，即磁场是连续的，没有磁单极子存在。

- 磁感应强度$\mathbf{B}$国际单位制中为牛顿/（安培$\cdot$米），成为特斯拉（T）。$1T=1N/(A\cdot m)$。
- 磁感应通量$\int_S \mathbf{B} \cdot d\vec{S}$单位是韦伯（Wb），$1Wb = 1T\cdot m^2$。
- 磁场强度$\mathbf{H}$单位是安培/米（$A/m$）。另一个单位奥斯特（Oe）：$1A\cdot m^{-1} = 4\times\pi\times10^{-3}Oe$
- 磁化率$\chi$单位是无量纲常数，磁导率$\mu = \mu_0(1+\chi)$，其中$\mu_0 = 4\pi\times10^{-7} H/m$，称为真空磁导率，$H=N\cdot A^{-2}$为亨利。

从描述磁场的基本定理推导出上面这个公式，要用到的就是毕奥-萨伐尔定律，这个定律像库仑定律一样是实验得到的，所以才能作为后续推导的基础。

由毕奥-萨伐尔定律可以写出磁场和空间中电流密度的关系，即$\vec{B(\vec{x})} = \dfrac{\mu_0}{4\pi} \int \vec{J}(\vec{x}') \times \dfrac{\vec{r}}{r^3}dV'$，其中$\vec{r}$是从电流元$\vec{J}(\vec{x}')$到$\vec{x}$的矢径。

下面开始推导，这个推导过程中用到了两个矢量分析的公式：

先用一个公式将上式化为另外的形式
$$\vec{B}(\vec{x}) = \frac{\mu_0}{4\pi} \int \vec{J}(\vec{x}') \times \frac{\vec{r}}{r^3}dV' = -\frac{\mu_0}{4\pi} \int \vec{J}(\vec{x}') \times \nabla\frac{1}{r}dV' $$

下面再用公式$\nabla\times(\phi \vec{A}) = \phi(\nabla\times\vec{A})+(\nabla\phi)\times\vec{A}$，其中$\phi = \dfrac{1}{r}$，$\vec{A} = \vec{J}(\vec{x}')$，代入上式得到

$$-\vec{J}(\vec{x}')\times\nabla \frac{1}{r} = \nabla\times(\frac{1}{r}\cdot\vec{J}(\vec{x}'))-\frac{1}{r}\nabla\times\vec{J}(\vec{x}')$$

其中$\nabla\times\vec{J}(\vec{x}') = 0$，因为$\vec{J}(\vec{x}')$是空间中一个确定的电流密度，不是$r$的函数，而$\nabla$算子是对 $\vec{r}$ 运算，所以$\nabla\times\vec{J}(\vec{x}') = 0$。
推出：
$$\vec{B}(\vec{x}) = -\frac{\mu_0}{4\pi} \int \vec{J}(\vec{x}') \times \nabla\frac{1}{r}dV' =\nabla\times \int_V \frac{1}{r}\cdot\vec{J}(\vec{x}') dV =\nabla\times \vec{A}$$
其中$\vec{A} =\int_V \frac{1}{r}\cdot\vec{J}(\vec{x}') dV$。
取散度，根据散度定理，得到：
$$\nabla\cdot\vec{B} = \nabla\cdot\nabla\times \vec{A} = 0$$
所以得到微分形式：
$$\nabla\cdot\vec{B} = 0$$

### 法拉第电磁感应定律
$$\oint_L \mathbf{E}\cdot d\vec{l} = -\frac{d\Phi}{dt}$$
$$\nabla\times\mathbf{E} = -\frac{\partial\mathbf{B}}{\partial t}$$
其中$\Phi$为磁感通量，法拉第电磁感应定理描述了变化的磁场产生电场的现象。确定其场的方向，需要先确定一个闭合回路方向，即为电场正向，然后观察穿过闭合曲面正向的磁通量增减情况，进一步确定产生的电场符号，从而确定方向是否于选定的回路方向相同。


根据实验，感应电动势与通过闭合回路的磁通量变化率成正比，即$\mathcal{E} = -\dfrac{d\Phi}{dt}$，其中$\Phi = \int_S \vec{B}\cdot d\vec{S}$，$\mathcal{E}$是感应电动势，$\Phi$是闭合回路所包围的磁通量。
感应电动势为电磁绕闭合回路$L$的积分，所以
$$\mathcal{E} = -\oint_L \mathbf{E}\cdot d\vec{l}
 = -\frac{d}{dt}\int_S \vec{B}\cdot d\vec{S}$$
若$L$为固定回路(是指不随时间改变吗？)，
则
$$\oint_L \mathbf{E}\cdot d\vec{l}= -\int_S \frac{\partial\mathbf{B}}{\partial t}\cdot d\vec{S}$$
根据斯托克斯公式，左边转化为旋度的面积分，则可以去掉两边的积分符号，得到
$$\nabla\times\mathbf{E} = -\frac{\partial\mathbf{B}}{\partial t}$$


### 安培环路定理
$$\oint_L \mathbf{H}\cdot d\vec{l} = \int_S \mathbf{J}\cdot d\vec{S}$$
安培环路定理是描述磁场的基本定理，由安培定律和毕奥-萨伐尔定律推导而来。在恒稳电流的磁场对任意闭合曲线的环流仅取决于通过闭合回路所包围面积内的电流。

### 位移电流
$$\mathbf{J}_d = \frac{\partial\mathbf{D}}{\partial t}$$
麦克斯韦定义了位移电流。时变电流可以通过真空电容器或者理想电介质容器，在电容器中传导的不是传导电流，而是位移电流。
当电流不再恒稳，包裹一般电容器的闭合曲线的磁场不再恒定，而是随时间变化，所以麦克斯韦引入位移电流。
考虑一个面积为$S$的平行板电容器，其两侧电路中具有电流$I = \dfrac{dq}{dt}$，可知无限大平板的附近，电场强度$E$为电荷密度和介质介电常数的比值$E=\dfrac{\sigma}{2\epsilon_0}$,双板的场方向相同,叠加为$E=\dfrac{\sigma}{\epsilon_0} =\dfrac{q}{\epsilon_0 S}$。充电时，随着时间变化进入电容器的电荷$q$也在变化进而会有变化的场产生, 根据高斯定理，穿出闭合曲面的电位移为$D = \epsilon_{0}E =\dfrac{q}{S}$，又其附近的电通量为电场和平板面积乘积$\Phi_D = ES = q$。综合上述结果可以得到：电通量对时间的变化率就等于电流$I=\dfrac{dq}{dt} = \dfrac{d\Phi_D}{dt} = \dfrac{d\mathbf{D}}{dt}\cdot \mathbf{S}$。

这个式子说明电位移通量的时间变化率等于电流，同时，在充电过程中，电流的方向是进入电容器的，位移电流的方向是离开电容器的，所以位移电流的方向与传导电流方向相同。
因此麦克斯韦认为可以把变化的电场看作一种电流，即位移电流。空间中某点的电位移随时间的变化率即为该点的位移电流密度$\mathbf{j}_d$，通过截面的电位移通量随时间的变化率即为该截面的位移电流$I_d$。
$$
\mathbf{j}_d = \frac{\partial\mathbf{D}}{\partial t}\\\\
I_d = \int_S \mathbf{j}_d \cdot d\vec{S}  = \frac{\partial}{\partial t} \int_S \mathbf{D} \cdot d\vec{S} = \int_S \frac{\partial\mathbf{D}}{\partial t} \cdot d\vec{S}= \frac{\partial\Phi_D}{\partial t}
$$
那么，电流密度和电流应该是位移电流和传导电流之和，即
$$\mathbf{J}_{total} = \mathbf{J}_d + \mathbf{J}_c$$
$$I_{total} = I + \frac{\partial\Phi_D}{\partial t} = \int_S \mathbf{j}\cdot d\vec{S} +\int_S \frac{\partial\mathbf{D}}{\partial t} \cdot d\vec{S}$$

在全电流的条件下，全电流的电流线始终是闭合的，有进有出，无头无尾: 
$$\oint_{S} \mathbf{J}_{total}\cdot d\mathbf{S} =0$$

### 安培-麦克斯韦定律
$$\oint_L \mathbf{H}\cdot d\vec{l} = \int_S \mathbf{J}\cdot d\vec{S} + \int_S \frac{\partial\mathbf{D}}{\partial t} \cdot d\vec{S}$$
$$\nabla\times\mathbf{H} = \mathbf{J}+\frac{\partial\mathbf{D}}{\partial t}$$
麦克斯韦在安培环路定理的基础上，将位移电流加到安培环路定理中，得到安培-麦克斯韦定律。
$\\$ 其表明，凡是存在变化电场的地方，其周围就一定有闭合的磁感应线。变化的电场产生的变化磁场符合右手定则。拇指指向$\frac{\partial\mathbf{D}}{\partial t}$, 四指指向即为感生磁场的方向。