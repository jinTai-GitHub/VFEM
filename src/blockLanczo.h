void OctreeVFEMmpi::genJacobi_WFEM(const MPI_Comm &comm, const std::string &save_dir, const std::string &save_prefix){
    int this_mpi_task_call = 2025061602; //任务类型
    int rank, size;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &size);
    bool isOutPutLog = false;
    if (rank==0) evalTimeInfoChrono("getJacobi_WFEM");
    //MPI通信类型
    MPI_Datatype complex_type;
    MPI_Type_contiguous(2, MPI_DOUBLE_PRECISION, &complex_type);
    MPI_Type_commit(&complex_type);
    bool IsSymmetric = true, isEvalTwoPart = true;
    int mpiBcastRoot=0, freqsSize;//定义需要同步的信息

    /*--------------初始化基本信息 -------------- */
    if (rank==0){
        MPI_Bcast(&this_mpi_task_call, 1, MPI_INT, mpiBcastRoot, comm);//广播任务类型，让本通信子的其他节点来这个函数。
        /*初始化数据*/
        freqsSize = this->freqsWFEM.size();
        /*预先分配雅可比矩阵*/
        this->jacobiWFEM.resize(this->yPredWFEM_matFormat.rows()*this->yPredWFEM_matFormat.cols(), this->modelSize);
    }

    /*广播频率数量,确定后续计算量*/
    MPI_Bcast(&freqsSize, 1, MPI_INT, mpiBcastRoot, comm);

    /*并行计算组装后的各个单元的质量矩阵的位置  CMCt */
    if (rank==0 && isOutPutLog) this->logger->info("genDistributedMats_CMCt...");
    this->genDistributedMats_CMCt(comm);

    /*并行计算伴随正演*/
    int LOOPS, LtROWS, LtCOLS, COLS_THIS_LOOP;
    double frequency;
    Eigen::MatrixXcd matVt_cols; /*每次mpi求解出来的多列Vt_cols  A @ Vt = Lt */
    Eigen::SparseMatrix<COMPLEX128_t> matLWFEM;
    for (int idFreq = 0; idFreq < freqsSize; idFreq++){
        /*  获取插值矩阵L，以及一些相关信息  */
        if (rank==0) {
            this->logger->trace("eval adjoint for freq_indice:{}...", idFreq);
            if(isOutPutLog) this->logger->trace("evalMatrixL_WFEM...");
            /*不在之前保存 matLWFEM ，重新算一下吧，应该计算量不大的*/
            this->evalMatrixL_WFEM(matLWFEM, this->matLLocWFEM, this->matLfreqWFEM.col(idFreq));
            /*统计计算列数量， WFEM_L.t.cols()*/
            Eigen::MatrixXcd matLWFEM_transpose = (matLWFEM*this->constrainMatrix).transpose();
            /* MPI_Bcast Lt 的大小， ROWS 需要广播，COLS 不需要，广播COLS_THIS_LOOP */
            LtCOLS = matLWFEM_transpose.cols();
            LtROWS= matLWFEM_transpose.rows();
            frequency = this->freqsWFEM[idFreq];
            /*每次求解的列数,太大可能mumps算得慢，或者内存不够用？太小则通信频繁*/
            int once_eval_cols = size; 
            /*余数不为0，则多一次求解, 根据rank_size 计算需要求解的次数 */ 
            LOOPS = LtCOLS/once_eval_cols + ((LtCOLS % once_eval_cols) ? 1 : 0);
            MPI_Bcast(&LtROWS, 1, MPI_INT, mpiBcastRoot, comm);/*广播矩阵行数*/
            MPI_Bcast(&LOOPS, 1, MPI_INT, mpiBcastRoot, comm);/*广播需要求解的次数*/
            MPI_Bcast(&frequency, 1, MPI_DOUBLE, mpiBcastRoot, comm);/*广播频率*/
        }else{
            MPI_Bcast(&LtROWS, 1, MPI_INT, mpiBcastRoot, comm);/*广播矩阵行数*/
            MPI_Bcast(&LOOPS, 1, MPI_INT, mpiBcastRoot, comm);/*广播需要求解的次数*/
            MPI_Bcast(&frequency, 1, MPI_DOUBLE, mpiBcastRoot, comm);/*广播频率*/
        }

        /*初始化mumps求解器*/
        if (rank==0&& isOutPutLog) this->logger->info("并行初始化mumps求解器...");
        MUMPSpp::ParallelMumpsSolver<COMPLEX128_t> mumpsPPSolver(comm); 
        mumpsPPSolver.set_logger(this->logger);

        /*根据当前的频率id,计算出路径， load state from save_dir and prefix*/
        if (rank==0&& isOutPutLog) this->logger->trace("从路径恢复MUMPS 的 LU 信息: {}", save_freq_dir.string());
        std::filesystem::path save_root_dir(save_dir);
        std::filesystem::path save_freq_dir = save_root_dir / ("freqIndice_" + std::to_string(idFreq));
        mumpsPPSolver.restoreState(save_freq_dir.string(), save_prefix);

        /*求解右端项 L.T, 子节点简单，摆在前面*/
        if (rank!=0){
            for (int idAdjoint = 0; idAdjoint < LOOPS; idAdjoint++){
                bool isSolveSuccess = mumpsPPSolver.solve(); //mpi并行求解
                Eigen::VectorXcd EpEs_sum(this->zipSize);
                Eigen::MatrixXcd jacobi_rowHost;//没有，不要初始化，直接赋值到host
                MPI_Bcast(&COLS_THIS_LOOP, 1, MPI_INT, mpiBcastRoot, comm);
                matVt_cols.resize(LtROWS, COLS_THIS_LOOP);//分配空间,本次求解出来的多列Vt_cols
                // 将全部列发送到其他节点, 本节点不会发送
                MPI_Bcast(matVt_cols.data(), LtROWS*COLS_THIS_LOOP, complex_type, mpiBcastRoot, comm);
                MPI_Bcast(EpEs_sum.data(), EpEs_sum.size(), complex_type, mpiBcastRoot, comm);
                evalDistributedJacobian(jacobi_rowHost,matVt_cols, comm, frequency, EpEs_sum);
            }//end for Loop eval adjoint
        }else{    
            for (int idAdjoint = 0; idAdjoint < LOOPS; idAdjoint++){
                /* 计算出本次迭代的计算量*/
                int start_col = idAdjoint * once_eval_cols;
                int try_endCols = start_col + once_eval_cols;
                if (try_endCols > LtCOLS) try_endCols = LtCOLS; //如果超过了总列数，则只取到总列数
                COLS_THIS_LOOP= try_endCols - start_col; //实际求解的列数
                
                /* log出一些必要的信息 */
                if(isOutPutLog) this->logger->info("伴随正演: total cols:{:6d}, eval_iter:{:4d}/{:4d}, cols:{:4d}", LtCOLS, idAdjoint+1,  LOOPS, COLS_THIS_LOOP);

                //直接求解在matLWFEM_transpose上
                //设置右端项 /*每次mpi求解输入的多列稀疏 matVt_cols_spIn, 稠密输入 or 输出 matVt_cols*/
                matVt_cols.resize(LtROWS, COLS_THIS_LOOP);//分配空间,本次求解出来的多列Vt_cols

                MUMPSpp::ParallelMumpsSolver<COMPLEX128_t>::EigenSparseMatrix matVt_cols_spIn = matLWFEM_transpose.block(0, start_col, LtROWS, COLS_THIS_LOOP).sparseView();


                mumpsPPSolver.setSpRhs(matVt_cols_spIn, Eigen::Map<MUMPSpp::ParallelMumpsSolver<COMPLEX128_t>::EigenDenseMatrix>(matVt_cols.data(), LtROWS, COLS_THIS_LOOP));/*稀疏输入, 稠密输出*/

                bool isSolveSuccess = mumpsPPSolver.solve();//mpi并行求解
                if (!isSolveSuccess) this->logger->error("WFEM solve failed");
                assert(isSolveSuccess && "WFEM solve failed");

                /*----- 根据求解得到的 Vt @(pApx +pBpx) */
                Eigen::MatrixXcd jacobi_rowHost;
                Eigen::VectorXcd EpEs_sum = this->matRhsWFEM.col(idFreq)+ this->constrainMatrix.transpose()*this->matPrimaryFieldWFEM.col(idFreq);
                // 广播列数
                MPI_Bcast(&COLS_THIS_LOOP, 1, MPI_INT, mpiBcastRoot, comm);
                // 将全部列发送到其他节点, 本节点不会发送
                MPI_Bcast(matVt_cols.data(), LtROWS*COLS_THIS_LOOP, complex_type, mpiBcastRoot, comm);
                MPI_Bcast(EpEs_sum.data(), EpEs_sum.size(), complex_type, mpiBcastRoot, comm);
                evalDistributedJacobian(jacobi_rowHost, matVt_cols, comm, frequency, EpEs_sum);
                this->jacobiWFEM.block(start_col, 0, COLS_THIS_LOOP, this->modelSize) = jacobi_rowHost;

#if true /*检查求解是否正确？*/
                COMPLEX128_t coeff_mFreq = 1.0i*2.0*M_PI*frequency;//非单元信息（源信息
                Eigen::SparseMatrix<COMPLEX128_t> matSys;
                matSys = this->matSystem_K + coeff_mFreq*(this->matSystem_M_Model + this->matSystem_M_NotModel);
                Eigen::MatrixXcd reconRHS = matSys*matVt_cols;
                Eigen::MatrixXcd orignRHS = matVt_cols_spIn.toDense();
                /*检测两个矩阵是否相似*/
                if (!reconRHS.isApprox(orignRHS, 1e-6)) {
                    this->logger->error("求解 Avt=L.T,似乎出问题了,reconRHS is not Approx orignRHS, reconRHS.norm:{:.4e}, orignRHS.norm:{:.4e}", reconRHS.norm(), orignRHS.norm());
                }else{
                    this->logger->warn("求解 Avt=L.T似乎没有问题,记得删掉这段代码");
                }
                double reaErr = (reconRHS - orignRHS).norm() / orignRHS.norm();
                if (reaErr > 1e-6) {
                    this->logger->error("reconRHS is not Approx orignRHS, reaErr:{:.4e}", reaErr);
                }else{
                    this->logger->warn("求解 Avt=L.T似乎没有问题,记得删掉这段代码");
                }
#endif
            }//end for Loop eval adjoint
        }



        /*本频率，正演,伴随应该都求过了，可以把文件删除了应该*/
        mumpsPPSolver.removeState();
    }//endfor freqs
    if (rank==0) this->logger->info("getJacobi_WFEM done in {:6.3f} s", evalTimeInfoChrono("getJacobi_WFEM")/1e6);
    return;
}//endfunc