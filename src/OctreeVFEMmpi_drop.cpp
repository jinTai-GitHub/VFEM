void OctreeVFEMmpi::runPredictionParallel(bool IsSymmetric, bool isEvalAdjoint)
{
    int rank,size,task,MPIerr;
    if(MPI_Comm_size(MPI_COMM_WORLD, &size)) std::cout<<"MPI_Comm_size failed\n"<<std::endl;
    if(MPI_Comm_rank(MPI_COMM_WORLD, &rank)) std::cout<<"MPI_Comm_rank failed\n"<<std::endl;
    if(rank==0) this->logger->trace("rank 0 runPredictionParallel...");
    Eigen::MatrixXcd saveEpbin;
    std::string saveEpbinPath = "./outs/AEM/jacobi_saveEp.bin";
    if(rank ==0){//root //请求同通信子的其它节点一起来这个函数 //初始化汇总信息
        task = 1+(int)isEvalAdjoint;
        int tagForThem =0;
        this->logger->trace("call local process in MPI...");
        MPI_Bcast(&task, 1, MPI_INT, 0, MPI_COMM_WORLD);
        this->logger->trace("set matrix init ...");
        this->simulationPPM.resize(3, this->multiSourceNum*this->multiFreqNum);
        this->simulationHs.resize(3, this->multiSourceNum*this->multiFreqNum);
        this->simulationHp.resize(3, this->multiSourceNum*this->multiFreqNum);
        this->yPred.resize(this->multiSourceNum*this->multiFreqNum,1);
        this->logger->trace("set isEvalAdjoint matrix init...");
        if(isEvalAdjoint){
            this->matJacobi_E.resize(this->multiSourceNum*this->multiFreqNum, this->modelSize);
            this->matJacobi_L.resize(this->multiSourceNum*this->multiFreqNum, this->modelSize);
            saveEpbin.resize(this->totalIndexEdgeNum, this->multiSourceNum);
            this->logger->trace("set saveEpbin;({},{})...", saveEpbin.rows(), saveEpbin.cols());
        }
    }
    if (rank==0) evalTimeInfoChrono("runTotalSimulation");
    bool isEvalTwoPart = true;
    MPI_Datatype complex_type;
    MPI_Type_contiguous(2, MPI_DOUBLE_PRECISION, &complex_type);
    MPI_Type_commit(&complex_type);
    // std::ofstream file("./logs/logs.log", std::ios::out);
    if(rank==0) this->logger->trace("NEW_SIMULATION checkConstrain...");
    MPI_Barrier(MPI_COMM_WORLD);
    this->checkConstrain();
    if(rank==0) this->logger->trace("checkConstrain finished, assembleSystemMatrx_twoPart...");
    MPI_Barrier(MPI_COMM_WORLD);
    this->assembleSystemMatrx_twoPart(IsSymmetric, isEvalTwoPart);
    MPI_Barrier(MPI_COMM_WORLD);
    if(rank==0) this->logger->trace("assembleSystemMatrx_twoPart finished, start Loop...");
    for (uint64_t idFreq = 0; idFreq < this->multiFreqNum; idFreq++){
        if(rank==0) this->logger->trace("Loop for frequency: {} with total {} freqs", this->multi_freqsForEachSource.coeff(idFreq), this->multiFreqNum);
        MPI_Barrier(MPI_COMM_WORLD);
        MUMPSEigenSolver mumpsSolver(MPI_COMM_WORLD, IsSymmetric);//创建求解器实例//全部的processor都需要创建
        MPI_Barrier(MPI_COMM_WORLD);
        if(rank==0) this->logger->trace("generated a MUMPS instance finished.");
        MPI_Barrier(MPI_COMM_WORLD);
        mumpsSolver._logger = this->logger;//给实例添加logger
        MPI_Barrier(MPI_COMM_WORLD);
        if(rank==0) this->logger->trace("assembleSystemMatrx_twoPart_Amat...");
        if (rank==0) mumpsSolver.isProvideRhs.reserve(size);//host 增加参数来控制每个进程是否提供RHS
        this->assembleSystemMatrx_twoPart_Amat(mumpsSolver, this->multi_freqsForEachSource.coeff(idFreq));
        if(rank==0) this->logger->trace("mumpsSolver.sparseMatrix nonZeros: {}",mumpsSolver.sparseMatrix.nonZeros());
        MPI_Barrier(MPI_COMM_WORLD);
        if(rank==0) this->logger->trace("analysisAndFactorization...");
//发送到每个进程，执行分解
        mumpsSolver.analysisAndFactorization();
//把多源任务动态发送到每个进程
//统计出多少次循环能计算完
        int LOOP = this->multiSourceNum/size + (this->multiSourceNum%size==0?0:1);
        if(rank==0) this->logger->trace("runPredictionParallel Freq {}, total loop: {:5d} for {:6d} sources states",
            this->multi_freqsForEachSource.coeff(idFreq), LOOP, this->multiSourceNum);
        for (int loop = 0; loop < LOOP; loop++){
            MPI_Barrier(MPI_COMM_WORLD);
            if(rank==0) this->logger->trace("runPredictionParallel Freq:{}, loop: {:5d}/{:5d}",this->multi_freqsForEachSource.coeff(idFreq), loop+1, LOOP);
            //计算本节点应该执行的任务
            int idPt = loop*size + rank;
            if (idPt >= this->multiSourceNum) idPt = 0;//本节点已经计算完，重复计算一个测点0占位吧
            if (rank == 0) {//统计一下哪些线程是有效的
                mumpsSolver.isProvideRhs[0] = true;//主线程提供数据，不提供的话不会进入本LOOP
                for (uint64_t dest = 1; dest < size; dest++){
                    int taskDest = dest+ idPt;
                    if (taskDest < this->multiSourceNum){
                        mumpsSolver.isProvideRhs[dest] = true;//该线程提供数据
                    }else{
                        mumpsSolver.isProvideRhs[dest] = false;//该线程不提供数据
                    }
                }
            }//endRoot isProvideRhs
            MPI_Barrier(MPI_COMM_WORLD);
            // if(rank==0) this->logger->trace("    AEMSourceInfo sourceInfo...");
            if (this->sourceInfoPtr != nullptr) {
                delete this->sourceInfoPtr;
            }//放在每次循环前面，这样计算完成后会留下最后一次的信息。
            this->sourceInfoPtr = new AEMSourceInfo((bool) this->multiSource_IsMagDipole.coeff(idPt),
                                    this->multi_freqsForEachSource.coeff(idFreq),
                                    this->multi_momentForEachSource.coeff(idFreq),
                                    this->multiSource_Loc.col(idPt),this->multiSource_Dir.col(idPt),
                                    this->multiTarget_Loc.col(idPt),this->multiTarget_Dir.col(idPt),
                                    this->integralRangeForMultiPoint);
            AEMSourceInfo &sourceInfo = this->sourceInfoPtr[0];//this->sourceInfoPtr[0]是引用指针指向的对象的引用
            MPI_Barrier(MPI_COMM_WORLD);
            // if(rank==0) this->logger->trace("    computeSingleSource...");
            this->computeSingleSource(sourceInfo, isEvalAdjoint);

            MPI_Barrier(MPI_COMM_WORLD);
            // if(rank==0) this->logger->trace("    solveWithMUMPS...");
            this->solveWithMUMPS(sourceInfo, mumpsSolver);//调用求解器求
            MPI_Barrier(MPI_COMM_WORLD);
            // if(rank==0) this->logger->trace("    eval_PPM_withIEmat...");
            this->eval_PPM_withIEmat(sourceInfo, isEvalAdjoint);//不耗时
            //汇总数据
            MPI_Barrier(MPI_COMM_WORLD);
            // if(rank==0) this->logger->trace("    gatherData...");
            Eigen::VectorXcd gatherData(10);
            gatherData<<sourceInfo.obsPPM3d.coeff(0), sourceInfo.obsPPM3d.coeff(1), sourceInfo.obsPPM3d.coeff(2),
                                sourceInfo.obsHs3d.coeff(0), sourceInfo.obsHs3d.coeff(1), sourceInfo.obsHs3d.coeff(2),
                                sourceInfo.obsHp3d.coeff(0), sourceInfo.obsHp3d.coeff(1), sourceInfo.obsHp3d.coeff(2),
                                sourceInfo.receiverDir.dot(sourceInfo.obsHs3d);///yObs 是观测二次场
            if (rank == 0) {//主线程汇总数据
                Eigen::MatrixXcd gatherDataALL(10, size);
                MPI_Gather(gatherData.data(), gatherData.size(), complex_type, gatherDataALL.data(), gatherData.size(), complex_type, 0, MPI_COMM_WORLD);
                Eigen::Vector3d tempDir_T,tempDir_R;
                for (uint64_t dest = 0; dest < size; dest++){
                    if(!mumpsSolver.isProvideRhs[dest]) break;//如果不提供数据，就不用循环了
                    int dataCol = idFreq*this->multiSourceNum+idPt+dest;
                    int sourceCol = idPt+dest;//第几个源位置
                    assert(gatherDataALL.rows()==10);
                    assert(gatherDataALL.cols()>=dest+1);
                    assert(dataCol<simulationPPM.cols());
                    assert(dataCol<simulationHs.cols());
                    assert(dataCol<simulationHp.cols());
                    assert(dataCol<yPred.size());
                    assert(sourceCol<this->multiSource_Dir.cols());
                    assert(sourceCol<this->multiTarget_Dir.cols());
                    this->simulationPPM.col(dataCol) << gatherDataALL.coeff(0,dest), gatherDataALL.coeff(1,dest), gatherDataALL.coeff(2,dest);
                    this->simulationHs.col(dataCol) << gatherDataALL.coeff(3,dest), gatherDataALL.coeff(4,dest), gatherDataALL.coeff(5,dest);
                    this->simulationHp.col(dataCol) << gatherDataALL.coeff(6,dest), gatherDataALL.coeff(7,dest), gatherDataALL.coeff(8,dest);
                    this->yPred.coeffRef(dataCol) = gatherDataALL.coeff(9,dest);
                }
            }else{//其他线程发送数据
                MPI_Gather(gatherData.data(), gatherData.size(), complex_type, NULL, gatherData.size(), complex_type, 0, MPI_COMM_WORLD);
            }
            
            if(isEvalAdjoint){
                MPI_Barrier(MPI_COMM_WORLD);
                // if(rank==0) this->logger->trace("    solveWithMUMPSAdjoint...");
                this->solveWithMUMPSAdjoint(sourceInfo, mumpsSolver);//调用求解器求解
                MPI_Barrier(MPI_COMM_WORLD);
                // if(rank==0) this->logger->trace("    gatherMatrix...");
                // 接收数据
                Eigen::MatrixXcd gatherMatrix;
                gatherMatrix.resize(this->modelSize, 2);
                gatherMatrix.col(0) = sourceInfo.jacobi_E_vecT.row(0);
                gatherMatrix.col(1) = sourceInfo.jacobi_L_vecT.row(0);
                MPI_Barrier(MPI_COMM_WORLD);
                // if(rank==0) this->logger->trace("    gatherMatrixALL...");
                if (rank == 0) {//主线程汇总数据
                    Eigen::MatrixXcd gatherMatrixALL(this->modelSize, 2*size);
                    MPI_Gather(gatherMatrix.data(), this->modelSize*2, complex_type, gatherMatrixALL.data(), this->modelSize*2, complex_type, 0, MPI_COMM_WORLD);
                    for (uint64_t dest = 0; dest < size; dest++){
                        if(!mumpsSolver.isProvideRhs[dest]) break;//如果不提供数据，就不用循环了
                        int dataRow = idFreq*this->multiSourceNum+idPt+dest;
                        this->matJacobi_E.row(dataRow) = gatherMatrixALL.col(2*dest);
                        this->matJacobi_L.row(dataRow) = gatherMatrixALL.col(2*dest+1);
                    }
                }else{//其他线程发送数据
                    MPI_Gather(gatherMatrix.data(), this->modelSize*2, complex_type, NULL, this->modelSize*2, complex_type, 0, MPI_COMM_WORLD);
                }
                

                /*把Ep保存一下*/
                if (rank == 0) {//主线程汇总数据
                    MPI_Gather(sourceInfo.ElecFieldPrimary.data(), sourceInfo.ElecFieldPrimary.size(), complex_type, saveEpbin.data()+saveEpbin.rows()*idFreq*LOOP*size+saveEpbin.rows()*loop*size, sourceInfo.ElecFieldPrimary.size(), complex_type, 0, MPI_COMM_WORLD);
                }else{
                    MPI_Gather(sourceInfo.ElecFieldPrimary.data(), sourceInfo.ElecFieldPrimary.size(), complex_type, NULL, NULL, complex_type, 0, MPI_COMM_WORLD);
                }
            }//end if(isEvalAdjoint)
        }//end for (int loop = 0; loop < LOOP; loop++)
        if (rank==0) writeMatrix(saveEpbinPath, saveEpbin.data(), saveEpbin.rows(), saveEpbin.cols(), true);
    }//end for (uint64_t idFreq = 0; idFreq < this->multiFreqNum; idFreq++)
    if (rank==0) this->logger->info("runTotalSimulation time cost: {:6.3f} s", evalTimeInfoChrono("runTotalSimulation")/1e6);
}


void OctreeVFEMmpi::simulation_WFEM(const MPI_Comm& comm, const bool& isEvalAdjoint){
    int rank, size;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &size);
    if (rank==0) evalTimeInfoChrono("simulation_WFEM");
    //MPI通信类型
    MPI_Datatype complex_type;
    MPI_Type_contiguous(2, MPI_DOUBLE_PRECISION, &complex_type);
    MPI_Type_commit(&complex_type);
    bool IsSymmetric = true, isEvalTwoPart = true;
    //定义需要同步的信息
    int mpiBcastRoot=0, freqsSize;
    if (rank==0){
        assert(this->freqsWFEM.size()>0 && "Error: freqsWFEM is empty");
        assert(this->receLocsWFEM.cols()>0 && "Error: receLocsWFEM is empty");
        assert(this->matPrimaryFieldWFEM.rows()>0 && "Error: matPrimaryFieldWFEM is empty");
        assert(this->matPrimaryFieldWFEM.cols()==this->freqsWFEM.size() && "Error: matPrimaryFieldWFEM's size is not correct");
        assert(this->receFieldsWFEM.cols()==this->receLocsWFEM.cols() && "Error: receFieldsWFEM's size is not correct");
        assert(this->receFieldsWFEM.rows()==6 && "Error: receFieldsWFEM's size is not correct");
        int task = 1+(int)isEvalAdjoint;
        MPI_Bcast(&task, 1, MPI_INT, mpiBcastRoot, comm);//广播任务类型，让本通信子的其他节点来这个函数。
        this->yPredWFEM_matFormat.resize(this->receFieldsWFEM.sum(), this->freqsWFEM.size());
        this->logger->info("checkConstrain...");
        this->checkConstrain();//检查约束条件
        this->logger->info("assembleSystemMatrx_twoPart...");
        this->assembleSystemMatrx_twoPart(IsSymmetric, isEvalTwoPart);//矩阵的主要计算量
        this->logger->info("eval_Rhs_WFEM...");
        eval_Rhs_WFEM(this->matRhsWFEM, this->matPrimaryFieldWFEM, this->freqsWFEM);//计算全部频率下的WFEM的右端项

        this->logger->info("evalMatrixL_Loc_WFEM...");
        evalMatrixL_Loc_WFEM(this->receLocsWFEM, this->receFieldsWFEM, this->matLLocWFEM, false);//计算全部接收点下的WFEM的矩阵L_right_mat
        this->logger->info("evalMatrixL_Freq_WFEM...");
        evalMatrixL_Freq_WFEM(this->receLocsWFEM, this->receFieldsWFEM, this->freqsWFEM, this->matLfreqWFEM);//计算全部频率下的WFEM的矩阵L_left_vec

        //同步信息
        freqsSize = this->freqsWFEM.size();
        MPI_Bcast(&freqsSize, 1, MPI_INT, 0, comm);//广播频率数量

        if (isEvalAdjoint){
            this->jacobiWFEM.resize(this->yPredWFEM_matFormat.rows()*this->yPredWFEM_matFormat.cols(), this->modelSize);
            /*计算质量矩阵几何部分对单元电导率的偏导数*/
            this->logger->info("genDistributedMats_CMCt...");
            this->genDistributedMats_CMCt(comm);
        }

    }else{//其余节点
        this->checkConstrain();//检查约束条件
        // this->assembleSystemMatrx_twoPart(IsSymmetric, isEvalTwoPart);//矩阵的主要计算量 这个好像其余节点不需要计算？除非改进到并行组装矩阵
        //同步信息
        MPI_Bcast(&freqsSize, 1, MPI_INT, mpiBcastRoot, comm);//广播频率数量
        if (isEvalAdjoint) this->genDistributedMats_CMCt(comm);
    }

    // 计算WFEM的解
    Eigen::SparseMatrix<COMPLEX128_t> matLWFEM, matSysWFEM_Upper;
    for (int idFreq = 0; idFreq < freqsSize; idFreq++){
        if (rank==0) this->logger->info("init mumpsPPSolver...");
        MUMPSpp::ParallelMumpsSolver<COMPLEX128_t> mumpsPPSolver(comm); //MPi并行求解器,同时初始化
        mumpsPPSolver.set_logger(this->logger);
        //forward simulation
        if (rank==0) {
            double freq = this->freqsWFEM[idFreq];
            this->logger->info("WFEM simulation for freq: {}", freq);
            //计算系统矩阵A（计算量小
            this->logger->trace("eval_sysMat_WFEM...");
            this->eval_sysMat_WFEM(matSysWFEM_Upper, freq); //计算WFEM的系统矩阵到 matSysWFEM_Upper
            this->logger->trace("setMatrix...");
            mumpsPPSolver.setMatrix(matSysWFEM_Upper);
            this->logger->trace("setRhs...");
            mumpsPPSolver.setRhs(Eigen::Map<MUMPSpp::ParallelMumpsSolver<COMPLEX128_t>::EigenDenseMatrix>(this->matRhsWFEM.data() + idFreq*this->matRhsWFEM.rows(), this->matRhsWFEM.rows(), 1));
            this->logger->trace("analyzeAndFactorize...");
            mumpsPPSolver.analyzeAndFactorize(); //mpi并行求解器，分析并计算LU分解

            this->logger->trace("solve...");
            bool isSolveSuccess = mumpsPPSolver.solve();//mpi并行求解
            if (!isSolveSuccess) this->logger->error("WFEM solve failed");
            assert(isSolveSuccess && "WFEM solve failed");

            this->logger->trace("evalMatrixL_WFEM...");// 计算矩阵L
            evalMatrixL_WFEM(matLWFEM, this->matLLocWFEM, this->matLfreqWFEM.col(idFreq));
            // 计算WFEM的解
            this->logger->trace("yPredWFEM_matFormat...");// 计算矩阵L
            this->logger->info("yPred_col_{} ({}, 1) = matL*matC*matEs_col_{} ({},{})*({},{})* ({}, 1)", 
                idFreq, this->yPredWFEM_matFormat.rows(),
                idFreq, matLWFEM.rows(), matLWFEM.cols(), this->constrainMatrix.rows(), this->constrainMatrix.cols(), this->matRhsWFEM.rows());
            this->yPredWFEM_matFormat.col(idFreq) = matLWFEM*(this->constrainMatrix*this->matRhsWFEM.col(idFreq)).sparseView();
            }else{
            mumpsPPSolver.analyzeAndFactorize(); //mpi并行求解器，分析并计算LU分解
            bool isSolveSuccess = mumpsPPSolver.solve(); //mpi并行求解
        }

        // 计算WFEM的Jacobi矩阵 伴随正演
        if (isEvalAdjoint){
            int adjoint_eval_num, rhs_rows, rhs_cols;
            Eigen::MatrixXcd matVt_cols;/*每次mpi求解出来的多列Vt_cols*/
            AEMSourceInfo adjointInfo;
            adjointInfo.rhs.resize(this->zipSize);
            adjointInfo.ElecFieldPrimary.resize(this->totalIndexEdgeNum);

            if (rank==0) {
                this->logger->info("eval adjoint__ jacobi");
                /*统计计算列数量， WFEM_L.t.cols()*/
                Eigen::MatrixXcd matLWFEM_transpose = (matLWFEM*this->constrainMatrix).transpose();
                /* MPI_Bcast*/
                rhs_cols = matLWFEM_transpose.cols();
                rhs_rows= matLWFEM_transpose.rows();
                int once_eval_cols = 2*size; //每次求解的列数,太大可能mumps算得慢，或者内存不够用？太小则通信频繁
                adjoint_eval_num = rhs_cols / once_eval_cols + ((rhs_cols % once_eval_cols) ? 1 : 0); /* 余数不为0，则多一次求解, 根据rank_size 计算需要求解的次数 */ 
                MPI_Bcast(&rhs_rows, 1, MPI_INT, mpiBcastRoot, comm);/*广播矩阵行数*/
                MPI_Bcast(&adjoint_eval_num, 1, MPI_INT, mpiBcastRoot, comm);/*广播需要求解的次数*/
                
                for (int idAdjoint = 0; idAdjoint < adjoint_eval_num; idAdjoint++){
                    int start_col = idAdjoint * once_eval_cols;
                    int try_endCols = start_col + once_eval_cols;
                    if (try_endCols > rhs_cols) try_endCols = rhs_cols; //如果超过了总列数，则只取到总列数
                    int solvec_col= try_endCols - start_col; //实际求解的列数
                    this->logger->info("adjoint: solve total cols:{:6d}, adjoint_eval_num:{:4d}/{:4d}, cols:{:4d}", rhs_cols, idAdjoint+1,  adjoint_eval_num, solvec_col);

                    //直接求解在matLWFEM_transpose上
                    //设置右端项 /*每次mpi求解输入的多列稀疏 matVt_cols_spIn, 稠密输入 or 输出 matVt_cols*/
                    matVt_cols.resize(rhs_rows, solvec_col);//分配空间,本次求解出来的多列Vt_cols
                    // matVt_cols = matLWFEM_transpose.block(0, start_col, rhs_rows, solvec_col);
                    // mumpsPPSolver.setRhs(Eigen::Map<MUMPSpp::ParallelMumpsSolver<COMPLEX128_t>::EigenDenseMatrix>(matVt_cols.data(), rhs_rows, solvec_col)); /*稠密输入输出*/

                    MUMPSpp::ParallelMumpsSolver<COMPLEX128_t>::EigenSparseMatrix matVt_cols_spIn = matLWFEM_transpose.block(0, start_col, rhs_rows, solvec_col).sparseView();
                    mumpsPPSolver.set_logger(this->logger);
                    mumpsPPSolver.setSpRhs(matVt_cols_spIn, Eigen::Map<MUMPSpp::ParallelMumpsSolver<COMPLEX128_t>::EigenDenseMatrix>(matVt_cols.data(), rhs_rows, solvec_col));/*稀疏输入, 稠密输出*/

                    bool isSolveSuccess = mumpsPPSolver.solve(); //mpi并行求解
                    if (!isSolveSuccess) this->logger->error("adjoint solve failed");
                    assert(isSolveSuccess && "adjoint solve failed");

                    // 广播列数
                    Eigen::MatrixXcd jacobi_rowHost;
                    double frequency = this->freqsWFEM[idFreq];
                    Eigen::MatrixXcd EpEs_sum = this->matRhsWFEM.col(idFreq)+ this->constrainMatrix.transpose()*this->matPrimaryFieldWFEM.col(idFreq);
                    MPI_Bcast(&solvec_col, 1, MPI_INT, mpiBcastRoot, comm);
                    // 将全部列发送到其他节点, 本节点不会发送
                    MPI_Bcast(matVt_cols.data(), rhs_rows*solvec_col, complex_type, mpiBcastRoot, comm);
                    MPI_Bcast(&frequency, 1, MPI_DOUBLE, mpiBcastRoot, comm);
                    MPI_Bcast(EpEs_sum.data(), EpEs_sum.size(), complex_type, mpiBcastRoot, comm);
                    evalDistributedJacobian(jacobi_rowHost, matVt_cols, comm, frequency, EpEs_sum,1);

                    this->jacobiWFEM.block(start_col, 0, solvec_col, this->modelSize) = jacobi_rowHost;
                }//end for Loop eval adjoint
            }else{
                MPI_Bcast(&rhs_rows, 1, MPI_INT, mpiBcastRoot, comm);/*广播矩阵行数*/
                MPI_Bcast(&adjoint_eval_num, 1, MPI_INT, mpiBcastRoot, comm);/*广播需要求解的次数*/
                for (int idAdjoint = 0; idAdjoint < adjoint_eval_num; idAdjoint++){
                    bool isSolveSuccess = mumpsPPSolver.solve(); //mpi并行求解

                    // 广播列数
                    int solvec_col;
                    double frequency;
                    Eigen::MatrixXcd EpEs_sum(this->zipSize,1);
                    Eigen::MatrixXcd jacobi_rowHost;//没有，不要初始化，直接赋值到host
                    MPI_Bcast(&solvec_col, 1, MPI_INT, mpiBcastRoot, comm);
                    matVt_cols.resize(rhs_rows, solvec_col);//分配空间,本次求解出来的多列Vt_cols
                    // 将全部列发送到其他节点, 本节点不会发送
                    MPI_Bcast(matVt_cols.data(), rhs_rows*solvec_col, complex_type, mpiBcastRoot, comm);
                    MPI_Bcast(&frequency, 1, MPI_DOUBLE, mpiBcastRoot, comm);
                    MPI_Bcast(EpEs_sum.data(), EpEs_sum.size(), complex_type, mpiBcastRoot, comm);
                    evalDistributedJacobian(jacobi_rowHost,matVt_cols, comm, frequency, EpEs_sum,1);
                }//end for Loop eval adjoint
            }//end mpi_bcast adjoint_eval_num
        }//end if isEvalAdjoint
        if (rank==0) this->logger->info("WFEM simulation for freq: {} done", this->freqsWFEM[idFreq]);
    }//end for Loop eval freq
    if (rank==0) this->logger->info("WFEM simulation done in {:6.3f} s", evalTimeInfoChrono("simulation_WFEM")/1e6);
    return;
}


void OctreeVFEMmpi::solveWithMUMPS(AEMSourceInfo &sourceInfo, MUMPSEigenSolver &solver){
    //slove linSystem in MUMPS START
    //############################################  method
    solver.solve(Eigen::Map<Eigen::VectorXcd> (sourceInfo.rhs.data(), this->zipSize), true);
    Eigen::Map<Eigen::MatrixXcd> EsDimensionReduction(sourceInfo.rhs.data(), this->zipSize, 1);
    Eigen::Map<Eigen::MatrixXcd> EsTotalEdge(sourceInfo.ElecFieldSecondary.data(), this->unZipSize, 1);
    EsTotalEdge = this->constrainMatrix*EsDimensionReduction;//把计算结果赋值到全部的棱边上
}

void OctreeVFEMmpi::solveWithMUMPSAdjoint(AEMSourceInfo &sourceInfo, MUMPSEigenSolver &solver)
{
    static int writeCount = 0;
    // COMPLEX128_t* rhsAdjoint = new COMPLEX128_t[this->zipSize]();
    // Eigen::Map<Eigen::MatrixXcd> matRhsAdjoint_solvedViT(rhsAdjoint, this->zipSize, 1);
    Eigen::MatrixXcd matRhsAdjoint_solvedViT(this->zipSize, 1);
    //this->receiverDir 指定到某一个具体的方向的接收装置
    matRhsAdjoint_solvedViT.noalias() = this->constrainMatrix.transpose()*sourceInfo.matIntgralEquationOfEs.transpose()*sourceInfo.receiverDir;
    //求解结果 viT直接保存在rhsAdjoint
    solver.solve(Eigen::Map<Eigen::VectorXcd> (matRhsAdjoint_solvedViT.data(), this->zipSize), true);
#if true
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    MPI_Datatype complex_type;
    MPI_Type_contiguous(2, MPI_DOUBLE_PRECISION, &complex_type);
    MPI_Type_commit(&complex_type);
    if(rank==0){
        Eigen::MatrixXcd block_Vts(this->zipSize, size);
        std::filesystem::path save_block_Dir("./outs/AEM");
        std::filesystem::path save_block_Vts = save_block_Dir / ("block_Vts_AEM1_"+std::to_string(writeCount)+".mtx");
        MPI_Gather(matRhsAdjoint_solvedViT.data(), this->zipSize, complex_type, block_Vts.data(), this->zipSize, complex_type, 0, MPI_COMM_WORLD);
        writeMatrix(save_block_Vts.string(), block_Vts.data(), this->zipSize, size, true);
        writeCount++;
    }else{
        MPI_Gather(matRhsAdjoint_solvedViT.data(), this->zipSize, complex_type, NULL, 0, complex_type, 0, MPI_COMM_WORLD);
    }
#endif

    //plan B 直接计算 jacobi.row(i) = vi Gi
    // Eigen::Map<Eigen::MatrixXcd> EsDimensionReduction(sourceInfo.rhs.data(), this->zipSize, 1);
    // this->evalAdjoint_Row(Eigen::Map<Eigen::MatrixXcd> (sourceInfo.jacobi_E_vecT.data(), 1, this->modelSize), EsDimensionReduction, matRhsAdjoint_solvedViT, sourceInfo.frequency);
    this->evalAdjoint_Row(sourceInfo, Eigen::Map<Eigen::MatrixXcd> (matRhsAdjoint_solvedViT.data(), this->zipSize, 1));//究极耗时间
    // delete[] rhsAdjoint;
}

void OctreeVFEMmpi::evalAdjoint_Row(AEMSourceInfo &sourceInfo, Eigen::Map<Eigen::MatrixXcd> solvedvT){
    assert(this->totalLeafCellPtr.size()>0);
    sourceInfo.jacobi_E_vecT.resize(1, this->modelSize);
    sourceInfo.jacobi_E_vecT.setZero();//伴随矩阵的某一个行。初始化为0
    Eigen::Map<Eigen::MatrixXcd> solvedEsd(sourceInfo.rhs.data(), this->zipSize, 1);
    double Frequency = sourceInfo.frequency;
    uint64_t sysRhsSize = this->zipSize;
    //只存储一列，因为整个矩阵是稠密的，只能这样才能算得了,本函数结束时候清空
    Eigen::MatrixXcd rhsBd_partical_x_col(sysRhsSize, 1);
    Eigen::MatrixXcd matA_partical_xi_dotEs(sysRhsSize, 1);//矩阵对xi的导数乘以Es

    //处理每个单元时候需要用到的中间变量
    Eigen::SparseMatrix<double> cellMatFT;//棱边变换
    std::vector<BinEdge *> cellEdgePtr;//变换后的棱边
    Eigen::MatrixXd matM;//单元质量矩阵，刚度矩阵全是一样的，不储存在这里
    COMPLEX128_t coeff_m, coeff_rhs, coeff_rhsAdjoint;
    uint64_t matSize;
    uint64_t sysRow,sysCol;
    COMPLEX128_t rhsVal;
    COMPLEX128_t cellEC;// 单元电导率EC
    int64_t indexMod=0;
    double mu = M_mu0*1.0;//暂时mu全部单元统一，后续可以更新在material中
    //遍历模型单元
    int rank;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    // sourceInfo.ElecFieldPrimary.setOnes();
    for(auto cellPtr: this->modCellsPtr){
        cellEC  = this->materials[this->MODEL][indexMod];//模型单元电导率被设置在了material中this->MODEL(or ->TOTAL)中
        cellEdgePtr.clear();
        cellPtr->getTransFromMat_new(cellMatFT, cellEdgePtr);
        matSize = cellMatFT.cols();
        // coeff_m = 1.0i*2.0*M_PI*Frequency*mu*cellEC;
        // coeff_rhs = -1.0i*2.0*M_PI*Frequency*mu*(cellEC - CellbackgroundEC);//移动到右边后多了个负号
        coeff_rhsAdjoint = -1.0i*2.0*M_PI*Frequency*mu;
        matM.resize(matSize, matSize);
        matM = Eigen::SparseMatrix<double>(cellMatFT.transpose())*this->matM_depth[cellPtr->depth]*cellMatFT;
        
        // 右端项对于单元参数的导数
        rhsBd_partical_x_col.setZero();
        for (int idRow=0; idRow<matSize; idRow++){
            assert(cellEdgePtr[idRow]->indexVersion==this->edgeIndexVersion);
            if(this->edgeIndexZip[cellEdgePtr[idRow]->index]<0){continue;}//这一行对应删除的棱边，不处理
            sysRow = this->edgeIndexZip[cellEdgePtr[idRow]->index];//有压缩后的棱边序号
            rhsVal=0.0;
            for (int idCol=0; idCol<matSize; idCol++){
                assert(cellEdgePtr[idCol]->indexVersion==this->edgeIndexVersion);
                if(this->edgeIndexZip[cellEdgePtr[idCol]->index]<0){ continue;}//这一列对应删除的棱边，不处理
                rhsVal+= matM.coeff(idRow, idCol)*sourceInfo.ElecFieldPrimary[cellEdgePtr[idCol]->index];
                //这里的ElecFieldPrimary是未压缩的，所以不能直接用sysCol来计算
            }//endfor
            //应该是等于，因为每个单元只会被遍历一遍，只会赋值一次
            rhsBd_partical_x_col.coeffRef(sysRow, 0) = coeff_rhsAdjoint*rhsVal;
        }//endfor
        // 系统矩阵对单元参数的导数
        matA_partical_xi_dotEs.setZero();//初始化为0
        for (int idRow=0; idRow<matSize; idRow++){
            if(this->edgeIndexZip[cellEdgePtr[idRow]->index]<0){continue;}//这一行对应删除的棱边，不处理
            sysRow = this->edgeIndexZip[cellEdgePtr[idRow]->index];//有压缩后的棱边序号
            for (int idCol=idRow; idCol<matSize; idCol++){
                //这一列对应删除的棱边，不处理
                if(this->edgeIndexZip[cellEdgePtr[idCol]->index]<0){ continue;}
                sysCol = this->edgeIndexZip[cellEdgePtr[idCol]->index];
                matA_partical_xi_dotEs.coeffRef(sysRow) += coeff_rhsAdjoint*matM.coeff(idRow,idCol)*solvedEsd.coeff(sysCol);
                if(idRow!=idCol){
                    matA_partical_xi_dotEs.coeffRef(sysCol) += coeff_rhsAdjoint*matM.coeff(idCol,idRow)*solvedEsd.coeff(sysRow);
                }// 对称的
            }//endFor inner
        }//endFor outer
        //移动到右边后多了个负号，没加在这里，负号加在 coeff_rhs 里了
        sourceInfo.jacobi_E_vecT.coeffRef(0, indexMod) =(solvedvT.transpose()*(rhsBd_partical_x_col+matA_partical_xi_dotEs)).coeff(0, 0);
        indexMod++;//模型单元序号
    }//endfor cell
}

bool OctreeVFEMmpi::isModCell(OcTreeCell *cellptr, double &maxDistance2)
{    
    static const double airSigma = 2e-5;
    // 如果单元电导率小于这个值，则认为空气单元，不参与反演， 这里有待更新
    if(cellptr->metrial.real() < airSigma) {
        return false;
#if MODEL_IS_ONLY_NOT_AIR //如果定义模型是版空间，则不考虑介质单元的状态，直接返回true
    }else{
        return true;
#endif
    }
    //下面的应该基本都是介质单元了，剔除太远的单元
    Eigen::Vector3d cellCenter;
    cellCenter<<cellptr->center.x, cellptr->center.y, cellptr->center.z;
    Eigen::Vector3d sLoc;
    //从两边往中间,可能要快一些
    for(uint64_t left=0,right=this->multiSourceNum-1; left<=right; ){
        //先左
        sLoc = 0.5*(this->multiSource_Loc.col(left) + this->multiTarget_Loc.col(left));
        if((cellCenter - sLoc).squaredNorm() < maxDistance2) return true;
        //再右
        sLoc = 0.5*(this->multiSource_Loc.col(right) + this->multiTarget_Loc.col(right));
        if((cellCenter - sLoc).squaredNorm() < maxDistance2) return true;
        if(left==right) break;
        left++;
        right--;
    }
    return false;
}

void OctreeVFEMmpi::updateMaterialsMatrix()
{
    // assert(this->multiSource_Loc.cols()>0);//已经设置过源信息了
    assert(this->integralRangeForMultiPoint.size()==6);//已经设置过积分方程footPrint了
    uint64_t cellNum = this->totalLeafCellPtr.size();
    //初始化检测
    if (this->materials.size() != 0){
        for (auto material : this->materials){
            delete[] material;
        }//删除全部属性
        this->materials.clear();//清空全部材料
        this->index_cellToMod.clear();
        this->index_modToCell.clear();
        this->modCellsPtr.clear();
        this->nonModCellsPtr.clear();
    }
    COMPLEX128_t *cellSigmaArr = new COMPLEX128_t[cellNum];
    this->index_cellToMod.reserve(cellNum);
    this->index_modToCell.reserve(cellNum);//多留一些空间，防止resize
    this->modCellsPtr.reserve(cellNum);
    this->nonModCellsPtr.reserve(cellNum);
    // wait for update
    std::vector<Eigen::Triplet<double>> tripletList_Model2Total;
    tripletList_Model2Total.reserve(cellNum);
    uint64_t countTotal=0;
    this->modelSize = 0;
    //获取积分方程footPrint区域大小
    Eigen::MatrixXd &footPrint = this->integralRangeForMultiPoint;
    double xDistance = (footPrint(0)+footPrint(1))>0? footPrint(1): -footPrint(0);
    double yDistance = (footPrint(2)+footPrint(3))>0? footPrint(3): -footPrint(2);
    double zDistance = (footPrint(4)+footPrint(5))>0? footPrint(5): -footPrint(4);
    double maxDistance2 = xDistance*xDistance + yDistance*yDistance + zDistance*zDistance;
#if LOCK_GROUND_METERIAL
    double groundDepth  = 20;
#else
    double groundDepth  = 0;
#endif

    //检测单元分类
    for (auto cellPtr : this->totalLeafCellPtr){
        cellSigmaArr[countTotal] = cellPtr->metrial;
        if(this->isModCell(cellPtr, maxDistance2) && cellPtr->center.z > groundDepth ){       //模型单元
            tripletList_Model2Total.push_back(Eigen::Triplet<double>(countTotal, this->modelSize, 1.0));
            this->index_cellToMod[countTotal] = this->modelSize;
            this->index_modToCell[this->modelSize] = countTotal;
            this->modCellsPtr.push_back(cellPtr);//添加到模型单元
            cellPtr->modIndex = this->modelSize;
            cellPtr->totalIndex = countTotal;
            this->modelSize++;
        }else{//非模型单元
            this->index_cellToMod[countTotal] = -1; //标记空气单元
            this->nonModCellsPtr.push_back(cellPtr);//添加到非模型单元
            cellPtr->modIndex = -1;
            cellPtr->totalIndex = countTotal;
        }
        countTotal++;
    }
    this->index_modToCell.shrink_to_fit(); //释放多余空间, cellToMod不需要释放, 必定填满
    this->modCellsPtr.shrink_to_fit();
    this->nonModCellsPtr.shrink_to_fit();
    this->updateModelMatrix.resize(countTotal, this->modelSize);
    //模型更新矩阵
    this->updateModelMatrix.setFromTriplets(tripletList_Model2Total.begin(), tripletList_Model2Total.end());
    COMPLEX128_t *cellSigmaModelArr = new COMPLEX128_t[this->modelSize];
    COMPLEX128_t *cellSigmaModelArr_Update = new COMPLEX128_t[this->modelSize];
    this->materials.push_back(cellSigmaArr);
    this->materials.push_back(cellSigmaModelArr);
    this->materials.push_back(cellSigmaModelArr_Update);
    Eigen::Map<Eigen::MatrixXcd> celltotalEC(cellSigmaArr, cellNum,1);
    Eigen::Map<Eigen::MatrixXcd> cellModEC(cellSigmaModelArr, this->modelSize,1);
    cellModEC = this->updateModelMatrix.transpose()*celltotalEC;//载入模型参数
    return;
}

void OctreeVFEMmpi::setlambda(double lambda_m, double lambda_diff1_x, double lambda_diff1_y, double lambda_diff1_z)
{
    assert(lambda_m>=0);
    assert(lambda_diff1_x>=0);
    assert(lambda_diff1_y>=0);
    assert(lambda_diff1_z>=0);
    this->lambda_m = lambda_m;
    this->lambda_diff1_x = lambda_diff1_x;
    this->lambda_diff1_y = lambda_diff1_y;
    this->lambda_diff1_z = lambda_diff1_z;
}
