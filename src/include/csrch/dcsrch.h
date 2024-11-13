#ifndef DCSRCH_H
#define DCSRCH_H

extern "C" {
//不管fortran用的大写还是小写函数名，cpp这里必须用大写
//编译Fortran代码时使用了某些选项（例如，某些编译器可能默认区分大小写）
//如果你在Fortran代码中声明了一个名为add的函数，并且你在编译Fortran代码时使用了-U选项，那么在C++代码中调用这个函数时，你必须使用大写字母：
//mpiifort 应该是默认启用了-U选项，所以函数名应该使用大写字母。

/// @brief 求满足Armijo准则和Wolfe准则？的步长
/// @param stp 步长
/// @param f 目标函数当前值 f(x)
/// @param g 目标函数当前梯度 f'(x)^T dx
/// @param ftol (不会改变)充分小的容差，用于判断目标函数是否充分减小
/// @param gtol (不会改变)曲率条件的容差，用于判断目标函数是否满足曲率条件
/// @param xtol (不会改变)可接受步骤的非负步长相对容差，用于判断是否收敛。如果sty和stx之间的相对差值小于xtol，则子程序退出并显示警告。
/// @param task 长度至少60字符串，初次输入时候置为START。 stp满足充分的减小（task = 'FG'）；stp满足曲率条件（task = 'CONV）task = 'WARN；不收敛。task = 'ERROR':输入参数错误。在退出时出现收敛、警告或错误，变量task包含信息。
/// @param stpmin (不会改变)输入stpmin是步长的非负下限。
/// @param stpmax (不会改变)步长的非负上限 
/// @param isave 维数为2的整数数组。
/// @param dsave 维数为13的双精度数组。
    void DCSRCH(double *stp, double *f, double *g, double *ftol, double *gtol, double *xtol, char *task, double *stpmin, double *stpmax, int *isave, double *dsave);
}
#endif // DCSRCH_H