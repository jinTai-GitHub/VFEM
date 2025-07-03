#ifndef LinearSearch_hpp
#define LinearSearch_hpp
#include "spdlog/spdlog.h"//日志库
#include "spdlog/sinks/basic_file_sink.h"//文件日志
#include "spdlog/sinks/stdout_color_sinks.h"//color need 应该是指多进程多线程之类的
#include <Eigen/Core>
#include <stdexcept>
#include <algorithm> /*std::min/max*/
namespace GSpp{

enum LINE_SEARCH_TERMINATION_CONDITION{
    LINESEARCH_BACKTRACKING_STRONG_WOLFE =1, // 强worlf 准则
};

template <typename Scalar = double>
class lsParam{
public:
    ///
    /// Absolute tolerance for convergence test.
    /// This parameter determines the absolute accuracy \f$\epsilon_{abs}\f$
    /// with which the solution is to be found. A minimization terminates when
    /// \f$||g|| < \max\{\epsilon_{abs}, \epsilon_{rel}||x||\}\f$,
    /// where \f$||\cdot||\f$ denotes the Euclidean (L2) norm. The default value is
    /// \c 1e-5.
    ///
    Scalar epsilon; //收敛性测试。 绝对值，epsilon_abs。 默认1e-5。 目标函数的梯度小于某 epsilon_abs, 或者 epsilon_rel* |X|
    ///
    /// Relative tolerance for convergence test.
    /// This parameter determines the relative accuracy \f$\epsilon_{rel}\f$
    /// with which the solution is to be found. A minimization terminates when
    /// \f$||g|| < \max\{\epsilon_{abs}, \epsilon_{rel}||x||\}\f$,
    /// where \f$||\cdot||\f$ denotes the Euclidean (L2) norm. The default value is
    /// \c 1e-5.
    ///
    Scalar epsilon_rel; //收敛性测试。相对值，epsilon_rel。默认1e-5。 目标函数的梯度小于某 epsilon_abs, 或者 epsilon_rel* |X|
    ///
    /// Distance for delta-based convergence test.
    /// This parameter determines the distance \f$d\f$ to compute the
    /// rate of decrease of the objective function,
    /// \f$f_{k-d}(x)-f_k(x)\f$, where \f$k\f$ is the current iteration
    /// step. If the value of this parameter is zero, the delta-based convergence
    /// test will not be performed. The default value is \c 0.
    ///
    int past;  // 收敛测试中控制基于前多少次的参数，默认是0，表示不使用
    ///
    /// Delta for convergence test.
    /// The algorithm stops when the following condition is met,
    /// \f$|f_{k-d}(x)-f_k(x)|<\delta\cdot\max(1, |f_k(x)|, |f_{k-d}(x)|)\f$, where \f$f_k(x)\f$ is
    /// the current function value, and \f$f_{k-d}(x)\f$ is the function value
    /// \f$d\f$ iterations ago (specified by the \ref past parameter).
    /// The default value is \c 0.
    ///
    Scalar delta; // 收敛测试，函数值与前past的差异小于delta*max(1,|f_k(x)|,|f_{k-d}(x)|)。这里很明显不对，为什么要多一个1呢，除非自己能控制f_k(x)的值
    ///
    /// The maximum number of iterations.
    /// The optimization process is terminated when the iteration count
    /// exceeds this parameter. Setting this parameter to zero continues an
    /// optimization process until a convergence or error. The default value
    /// is \c 0.
    ///
    int max_iterations; // 反演迭代次数，默认是0，表示不限制迭代次数
    ///
    /// The line search termination condition.
    /// This parameter specifies the line search termination condition that will be used
    /// by the LBFGS routine. The default value is `LBFGS_LINESEARCH_BACKTRACKING_STRONG_WOLFE`.
    ///
    int linesearch; // linesearch 线搜索方法，默认是LBFGS_LINESEARCH_BACKTRACKING_STRONG_WOLFE
    ///
    /// The maximum number of trials for the line search.
    /// This parameter controls the number of function and gradients evaluations
    /// per iteration for the line search routine. The default value is \c 20.
    ///
    int max_linesearch;// max_linesearch=20 控制线搜索的次数
    ///
    /// The minimum step length allowed in the line search.
    /// The default value is \c 1e-20. Usually this value does not need to be
    /// modified.
    ///
    Scalar min_step;// min_step 控制步长，防止步长过小
    ///
    /// The maximum step length allowed in the line search.
    /// The default value is \c 1e+20. Usually this value does not need to be
    /// modified.
    ///
    Scalar max_step; // max_step 控制步长，防止步长过大
    ///
    /// A parameter to control the accuracy of the line search routine.
    /// The default value is \c 1e-4. This parameter should be greater
    /// than zero and smaller than \c 0.5.
    ///
    Scalar ftol; // ftol 控制amijo准则的稀疏，一般取一个很小的值 1e-4，保证收敛
    ///
    /// The coefficient for the Wolfe condition.
    /// This parameter is valid only when the line-search
    /// algorithm is used with the Wolfe condition.
    /// The default value is \c 0.9. This parameter should be greater
    /// the \ref ftol parameter and smaller than \c 1.0.
    ///
    Scalar wolfe; //wolfe 控制wolfe准则，一般取0.9
    lsParam()
    {
        // clang-format off
        epsilon        = Scalar(1e-5);
        epsilon_rel    = Scalar(1e-5);
        delta          = Scalar(0);
        max_iterations = 0;
        linesearch     = LINE_SEARCH_TERMINATION_CONDITION::LINESEARCH_BACKTRACKING_STRONG_WOLFE;
        max_linesearch = 20;
        min_step       = Scalar(1e-20);
        max_step       = Scalar(1e+20);
        ftol           = Scalar(1e-4);
        wolfe          = Scalar(0.9);
        // clang-format on
    }
    /// Checking the validity of L-BFGS parameters.
    /// An `std::invalid_argument` exception will be thrown if some parameter
    /// is invalid.
    ///
    inline void check_param() const
    {
        if (epsilon < 0)
            throw std::invalid_argument("'epsilon' must be non-negative");
        if (epsilon_rel < 0)
            throw std::invalid_argument("'epsilon_rel' must be non-negative");
        if (past < 0)
            throw std::invalid_argument("'past' must be non-negative");
        if (delta < 0)
            throw std::invalid_argument("'delta' must be non-negative");
        if (max_iterations < 0)
            throw std::invalid_argument("'max_iterations' must be non-negative");
        if (linesearch > LINE_SEARCH_TERMINATION_CONDITION::LINESEARCH_BACKTRACKING_STRONG_WOLFE)
            throw std::invalid_argument("unsupported line search termination condition");
        if (max_linesearch <= 0)
            throw std::invalid_argument("'max_linesearch' must be positive");
        if (min_step < 0)
            throw std::invalid_argument("'min_step' must be positive");
        if (max_step < min_step)
            throw std::invalid_argument("'max_step' must be greater than 'min_step'");
        if (ftol <= 0 || ftol >= 0.5)
            throw std::invalid_argument("'ftol' must satisfy 0 < ftol < 0.5");
        if (wolfe <= ftol || wolfe >= 1)
            throw std::invalid_argument("'wolfe' must satisfy ftol < wolfe < 1");
        return;
    }
};



    
/// A line search algorithm for the strong Wolfe condition. 
template <typename dataType, typename Scalar=double>
class LineSearchNocedalWright
{
private:
    using Vector = Eigen::Matrix<dataType, Eigen::Dynamic, 1>;

    // Use {fx_lo, fx_hi, dg_lo} to make a quadratic interpolation of
    // the function, and the fitted quadratic function is used to
    // estimate the minimum
    static Scalar quad_interp(const Scalar& step_lo, const Scalar& step_hi,
        const Scalar& fx_lo, const Scalar& fx_hi, const Scalar& dg_lo)
    {
        using std::abs;

        // polynomial: p (x) = c0*(x - step)² + c1。 构造一个二次多项式 返回拟合的二次函数的极小值step,因此构造项目定（x-step）
        // conditions: p (step_hi) = fx_hi
        //             p (step_lo) = fx_lo
        //             p'(step_lo) = dg_lo
        // 引入smid 变量转化原方程。 将函数值带入二次多项式，得到拟合的二次函数的极小值step
        // eq_01 :  c0*{ smid - 0.5*sdiff- step}² + c1 = fx_lo
        // eq_02 :  c0*{ smid + 0.5*sdiff- step}² + c1 = fx_hi
        // eq_03 :  2*c0*{step_lo - step} = dg_lo
        // result:  step = (fdiff*step_lo - sdiff*smid*dg_lo) / (fdiff - sdiff*dg_lo)
        
        // We allow fx_hi to be Inf, so first compute a candidate for step size,
        // and test whether NaN occurs
        const Scalar fdiff = fx_hi - fx_lo;
        const Scalar sdiff = step_hi - step_lo;
        const Scalar smid = (step_hi + step_lo) / Scalar(2);
        Scalar step_candid = fdiff * step_lo - smid * sdiff * dg_lo;
        step_candid = step_candid / (fdiff - sdiff * dg_lo);

        // 如果计算的结果不太好，则使用二分法直接用smid输出。
        // In some cases the interpolation is not a good choice
        // This includes (a) NaN values; (b) too close to the end points; (c) outside the interval
        // In such cases, a bisection search is used
        const bool candid_nan = !(std::isfinite(step_candid));
        const Scalar end_dist = (std::min)(abs(step_candid - step_lo), abs(step_candid - step_hi));
        const bool near_end = end_dist < Scalar(0.01) * abs(sdiff);
        const bool bisect = ( candid_nan ||
            (step_candid <= (std::min)(step_lo, step_hi) ) ||
            (step_candid >= (std::max)(step_lo, step_hi) ) ||
            near_end);/*用括号括起来*/
        const Scalar step = bisect ? smid : step_candid;
        return step;
    }

public:
    ///
    /// Line search by Nocedal and Wright (2006).
    ///
    /// \param f        A function object such that `f(x, grad, drt,  dg)` returns the
    ///                 objective function value at `x`, and overwrites `grad` with
    ///                 the gradient.
    /// \param param    Parameters for the L-BFGS algorithm.
    /// \param xp       The current point.
    /// \param drt      The current moving direction.
    /// \param step_max The upper bound for the step size that makes x feasible.
    ///                 Can be ignored for the L-BFGS solver.
    /// \param step     In: The initial step length.
    ///                 Out: The calculated step length.
    /// \param expansion In: The expansion factor.
    /// \param fx       In: The objective function value at the current point.
    ///                 Out: The function value at the new point.
    /// \param grad     In: The current gradient vector.
    ///                 Out: The gradient at the new point.
    /// \param dg       In: The inner product between drt and grad.
    ///                 Out: The inner product between drt and the new gradient.
    /// \param x        Out: The new point moved to.
    ///
    template <typename Foo>
    static bool GSppLineSearch(Foo& f, const lsParam<Scalar>& param,
                           const Vector& xp, const Vector& drt, const Scalar& step_max,
                           Scalar& step, Scalar& expansion, Scalar& fx, Vector& grad, Scalar& dg, Vector& x, std::shared_ptr<spdlog::logger> _logger)
    {
        // Check the value of step
        if (step <= Scalar(0)){
            _logger->error("LinSearch: 初始步长必须为正!!, step = {:.4e}, set to 1.0....", step);
            step = Scalar(1.0); //如果step小于等于0，则设置为1.0
            // throw std::invalid_argument("'step' must be positive");
        }

        if (param.linesearch != LINE_SEARCH_TERMINATION_CONDITION::LINESEARCH_BACKTRACKING_STRONG_WOLFE){
            _logger->error("LinSearch: 只能为wolfe准则..");
            // throw std::invalid_argument("'param.linesearch' must be 'LINESEARCH_BACKTRACKING_STRONG_WOLFE' for LineSearchNocedalWright");
        }
            
        // To make this implementation more similar to the other line search
        // methods in LBFGSpp, the symbol names from the literature
        // ("Numerical Optimizations") have been changed.
        // Literature | LBFGSpp
        // -----------|--------
        // alpha      | step
        // phi        | fx
        // phi'       | dg

        // The expansion rate of the step size
        // const Scalar expansion = Scalar(2); //步长增大率

        // Save the function value at the current x
        const Scalar fx_init = fx; //初始函数值
        // Projection of gradient on the search direction
        const Scalar dg_init = dg; //初始梯度值
        // Make sure d points to a descent direction
        if (dg_init > Scalar(0)) //梯度方向必须为负数
        {
            _logger->error("LinSearch: Bracketing 扩张搜索:ERROR. 初始梯度大于0!!!");
            // throw std::logic_error("the moving direction increases the objective function value");
        }
        const Scalar test_decr = param.ftol * dg_init,  // Sufficient decrease  线搜索必须在这个曲线下
            test_curv = -param.wolfe * dg_init;         // Curvature 步长处的斜率要求要大于这个值， 负号是为了把这个数值转为正的。后续直接比较斜率绝对值小于这个值即可

        // Ends of the line search range (step_lo > step_hi is allowed)
        // We can also define dg_hi, but it will never be used
        Scalar step_hi=1e20, fx_hi;
        Scalar step_lo = Scalar(0), fx_lo = fx_init, dg_lo = dg_init;
        // We also need to save x and grad for step=step_lo, since we want to return the best
        // step size along the path when strong Wolfe condition is not met
        Vector x_lo = xp, grad_lo = grad;

        // STEP 1: Bracketing Phase 这个阶段使用回退法（放大步长）来找到步长的区间（step_lo, step_hi）
        //   Find a range guaranteed to contain a step satisfying strong Wolfe.
        //   The bracketing phase exits if one of the following conditions is satisfied:
        //   (1) Current step violates the sufficient decrease condition 步长不满足条件 Armijo condition
        //   (2) Current fx >= previous fx 目标函数值变大了
        //   (3) Current dg >= 0 梯度大于了0
        //   (4) Strong Wolfe condition is met 满足强Wolfe条件
        //
        //   (4) terminates the whole line search, and (1)-(3) go to the zoom phase
        //
        //   See also:
        //     "Numerical Optimization", "Algorithm 3.5 (Line Search Algorithm)".
        int iter = 0;
        for (;;)
        {
            _logger->info("LinSearch: Bracketing 扩张搜索: iter:{:4d}, step:{:.4e}, loAndhi: ({:.4e},{:.4e})", iter, step, step_lo, step_hi);
            // Evaluate the current step size
            x.noalias() = xp + step * drt;
            fx = f(x);
            _logger->info("LinSearch: Bracketing 扩张搜索: iter:{:4d}, fx:{:.10e}, step:{:.4e}, loAndhi: ({:.4e},{:.4e})", iter, fx, step, step_lo, step_hi);
            // Test the sufficient decrease condition
            if (fx - fx_init > step * test_decr || (Scalar(0) < step_lo && fx >= fx_lo))
            {//不满足条件 Armijo condition或者 || 不是第一次迭代并且这次目标函数比上次变大了
                // Case (1) and (2)
                if (fx - fx_init > step * test_decr ) 
                    _logger->info("LinSearch: Bracketing 扩张搜索: 退出 exit. 不满足Armijo. fx:{:.10e} 大于 fx0:{:.10e}+step:{:.4e} * test_decr:{:.10e}", fx, fx_init, step, test_decr);
                if (Scalar(0) < step_lo && fx >= fx_lo) 
                    _logger->info("LinSearch: Bracketing 扩张搜索: 退出 exit. fx大于前一个fx. fx:{:.10e}> fx_lo:{:.10e}", fx, fx_lo);
                step_hi = step;
                fx_hi = fx;
                // dg_hi = dg;
                break;  /// 这里break 跳出循环，进入zoom phase, 在 （step_lo, step_hi）中寻找满足条件的步长
            }
            // If reaching here, then the sufficient decrease condition is satisfied

            // Test the curvature condition
            f.computeGradient(grad);
            dg = drt.dot(grad);
            _logger->info("LinSearch: Bracketing 扩张搜索:iter:{:4d}, fx:{:.10e}, fx0:{:.10e} dg:{:.10e}, c2*dg0:{:.10e}", iter, fx, fx_init, dg, test_curv);
            if (std::abs(dg) <= test_curv) {//强worlf 条件
                _logger->info("LinSearch: Bracketing 扩张搜索:exit. 找到满足强wolfe条件. step:{:.4e}, fx:{:.10e}, dg:{:.10e}", step, fx, dg);
                return true;  // Case (4)
            }

            _logger->info("LinSearch: Bracketing 扩张搜索:更新迭代参数. step_lo to step, step_hi to step_lo...");
            step_hi = step_lo; // 这里 step_hi 是上一步的值(here)，或者一个更大的值，不满足amijo准则 case (1),(2)
            fx_hi = fx_lo;
            // dg_hi = dg_lo;
            step_lo = step;
            fx_lo = fx;// 这里 step_lo 一直满足amijo的准则
            dg_lo = dg;
            // Move x and grad to x_lo and grad_lo, respectively
            x_lo.swap(x);
            grad_lo.swap(grad);

            if (dg >= Scalar(0)) {
                _logger->info("LinSearch: Bracketing 扩张搜索:exit. dg 大于0. step:{:.4e}, fx:{:.10e}, dg:{:.10e}", step, fx, dg);
                break;  // Case (3) 
            }/// 这里break 跳出循环，进入zoom phase, 在 （step_hi, step_lo）中寻找满足条件的步长, 两个反了
                
            iter++;
            // If we have used up all line search iterations in the bracketing phase,
            // it means every new step decreases the objective function. Of course,
            // the strong Wolfe condition is not met, but we choose not to raise an
            // exception; instead, we return the best step size so far. This means that
            // we exit the line search with the most recent step size, which has the
            // smallest objective function value during the line search
            if (iter >= param.max_linesearch)
            {
                // throw std::runtime_error("the line search routine reached the maximum number of iterations");
                _logger->warn("LinSearch: Bracketing 扩张搜索:达到最大迭代次数.返回step_lo. iter:{:4d}, step:{:.4e}, fx:{:.10e}, dg:{:.10e}", iter, step, fx, dg);
                // At this point we can guarantee that {step, fx, dg}=={step, fx, dg}_lo
                // But we need to move {x, grad}_lo back before returning
                x.swap(x_lo);// 达到了最大线收索次数，直接返回当前步长，不进入zoom phase了
                grad.swap(grad_lo);
                return true;
            }

            // If we still stay in the loop, it means we can expand the current step
            // _logger->info("LinSearch: Bracketing Phase. 增大步长. expand step. iter:{}, step:{}->{}", iter, step, step*expansion);
            step *= expansion;
            // expansion = (expansion<10)? expansion*2:expansion;
        }

        // STEP 2: Zoom Phase  在步长的区间（step_lo, step_hi）使用插值法来找到最合适的步长
        //   Given a range (step_lo,step_hi) that is guaranteed to
        //   contain a valid strong Wolfe step value, this method
        //   finds such a value.
        //
        //   If step_lo > 0, then step_lo is, among all step sizes generated so far and
        //   satisfying the sufficient decrease condition, the one giving the smallest
        //   objective function value.
        //
        //   See also:
        //     "Numerical Optimization", "Algorithm 3.6 (Zoom)".
        for (;;)
        {
            //  step_lo 一直满足amijo的准则
            //  step_hi 是step_lo上一步的值。或者一个更大的值，不满足amijo准则 case (1),(2)
            // Use {fx_lo, fx_hi, dg_lo} to make a quadratic interpolation of
            // the function, and the fitted quadratic function is used to
            // estimate the minimum
            _logger->warn("LinSearch: Zoom Phase 插值搜索: iter:{:4d}, step:{:.4e} in ({:.4e},{:.4e})", iter, step, step_lo, step_hi);
            _logger->warn("LinSearch: Zoom Phase 插值搜索: iter:{:4d}, lo:step:{:.4e}, fx:{:.10e}, dg:{:.10e}",iter, step_lo, fx_lo, dg_lo);
            _logger->warn("LinSearch: Zoom Phase 插值搜索: iter:{:4d}, hi:step:{:.4e}, fx:{:.10e}",iter, step_hi, fx_hi);
            step = quad_interp(step_lo, step_hi, fx_lo, fx_hi, dg_lo);
            _logger->info("LinSearch: Zoom Phase 插值搜索: iter:{:4d}, new step:{:.4e}",iter, step);
            // Evaluate the current step size
            x.noalias() = xp + step * drt;
            fx = f(x);
            _logger->info("LinSearch: Zoom Phase 插值搜索: iter:{:4d}, step:{:.4e}, fx:{:.10e}",iter, step, fx);
            // Test the sufficient decrease condition
            if (fx - fx_init > step * test_decr || fx >= fx_lo)
            {//新的点仍然不满足 amijo 准则，新的值赋值给step_hi
                if (step == step_hi){
                    _logger->error("LinSearch: Zoom Phase: the line search routine failed, possibly due to insufficient numeric precision");
                    // throw std::runtime_error("the line search routine failed, possibly due to insufficient numeric precision");
                    return false;
                }
                if(fx - fx_init > step * test_decr ) 
                _logger->info("LinSearch: Zoom Phase 插值搜索: 不满足Armijo. step:{:.4e}, fx:{:.10e}, fx0:{:.10e}, step*test_decr:{:.10e}", step, fx, fx_init, step * test_decr);
                if(fx >= fx_lo)
                _logger->info("LinSearch: Zoom Phase 插值搜索: 比step_lo还大. step:{:.4e}, fx:{:.10e}, fx_lo:{:.10e}", step, fx, fx_lo);
                _logger->info("LinSearch: Zoom Phase 插值搜索: 缩小区间. ({:.4e},{:.4e}) ==> ({:.4e},{:.4e})",step_lo, step_hi, step_lo, step);
                step_hi = step;
                fx_hi = fx;
                // dg_hi = dg;
            }else{//满足 sufficient decrease condition，Test the curvature condition
                
                
                f.computeGradient(grad);
                dg = drt.dot(grad);
                _logger->info("LinSearch: Zoom Phase 插值搜索:iter:{:4d}, fx_lo:{:.10e}, fx:{:.10e}, dg:{:.10e}, dg_lo:{:.10e}, test_curv:{:.10e}", iter, fx_lo, fx, dg, dg_lo, test_curv);

                if (std::abs(dg) <= test_curv) {//满足curvature condition
                    _logger->info("LinSearch: Zoom Phase 插值搜索:exit. 找到满足强wolfe条件.iter:{:4d}, step:{:.4e}, fx:{:.10e}, dg:{:.10e}",iter, step, fx, dg);
                    return true; //直接返回，x,fx已经保存了
                }
                /*既然满足amojo条件，说明接下来 step_lo应该移动到这个点， step_lo需要梯度信息，进行插值，所以，计算梯度*/
                /*step_lo 移动到step, 那么下次迭代的区间，还需要确定step_hi，取决于step最低点在哪个区间：
                case 11.step_hi应该移动到step_lo, 下次迭代在 step_lo     ~   step(step_lo);
                case 22.step_h 不移动，         下次迭代在 step(step_lo)~   step_hi*/
                if (dg * (step_hi - step_lo) >= Scalar(0)){
                    /*case 11, 最低点处于 step_lo~step之间，移动step_hi到step_lo, step_lo到step*/
                    _logger->info("LinSearch: Zoom Phase 插值搜索: 区间调整, iter:{:4d}, step_hi:{:.4e} ==> step_lo:{:.4e}", iter, step_hi, step_lo);
                    step_hi = step_lo;
                    fx_hi = fx_lo;
                    // dg_hi = dg_lo;
                }

                if (step == step_lo){
                     _logger->error("LinSearch: Zoom Phase 插值失败: error, step==step_lo!!!,possibly due to insufficient numeric precision");
                    // throw std::runtime_error("LinSearch: Zoom Phase: the line search routine failed, possibly due to insufficient numeric precision");
                    return false;
                }
                    
                // 显然，不更新step_hi,到了这里就应该更新step_lo了，
                // step_lo仍然是满足aimijo准则的。
                // If reaching here, then the current step satisfies sufficient decrease condition
                _logger->info("LinSearch: Zoom Phase 插值搜索: 区间调整, iter:{:4d}, step_lo:{:.4e} ==> step:{:.4e}", iter, step_lo, step);
                step_lo = step;
                fx_lo = fx;
                dg_lo = dg;
                _logger->info("LinSearch: Zoom Phase 插值搜索: 区间调整 新区间: ({:.4e} ,{:.4e})", step_lo, step_hi);
                // Move x and grad to x_lo and grad_lo, respectively
                x_lo.swap(x);
                grad_lo.swap(grad);
            }

            iter++;
            //达到最大迭代次数，那么就返回step_lo
            // If we have used up all line search iterations in the zoom phase,
            // then the strong Wolfe condition is not met. We choose not to raise an
            // exception (unless no step satisfying sufficient decrease is found),
            // but to return the best step size so far, i.e., step_lo
            if (iter >= param.max_linesearch)
            {
                // throw std::runtime_error("the line search routine reached the maximum number of iterations");
                if (step_lo <= Scalar(0)){
                     _logger->info("LinSearch: Zoom Phase 插值搜索: ERROR, step_lo{:.4e}<=0", step_lo);
                    // throw std::runtime_error("the line search routine failed, unable to sufficiently decrease the function value");
                    return false;
                }
                // Return everything with _lo
                step = step_lo;
                fx = fx_lo;
                dg = dg_lo;
                _logger->warn("LinSearch: Zoom Phase 插值搜索:达到最大迭代次数.返回step_lo. iter:{:4d}, step:{:.4e}, fx:{:.10e}, dg:{:.10e}", iter, step, fx, dg);
                // Move {x, grad}_lo back
                x.swap(x_lo);
                grad.swap(grad_lo);
                return true;
            }
        }
    }
};//end class LinearSearch

};
#endif /* LinearSearch_hpp */