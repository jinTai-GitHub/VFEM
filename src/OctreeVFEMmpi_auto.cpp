
auto OctreeVFEMmpi::getEp_AEM_RW(const MPI_Comm &comm, AEMSourceInfo &sourceInfo, const std::string &save_dir, const std::string &save_prefix)
{
    assert(this->totalIndexEdgeNum>0 && "totalIndexEdgeNum must be larger than 0");
    assert(this->edgeIndexZip.size()==this->totalIndexEdgeNum && "edgeIndexZip.size() must be equal to totalIndexEdgeNum");
    int rank, size, mpiRoot = 0;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &size);
    
    /*检查文件夹是否存在, 不存在则创建*/
    std::filesystem::path save_dir_path(save_dir);
    if (rank==mpiRoot && !std::filesystem::exists(save_dir_path)) std::filesystem::create_directory(save_dir_path);

    /*计算出本文件名字，组合多个信息来生成文件名，避免因为改参数导致文件读写错误*/
    int EpSize = this->totalIndexEdgeNum;
    std::string save_Ep_name = save_prefix + "_size"+ std::to_string(EpSize) + "_EpDm.mtx";
    std::filesystem::path save_Ep_name_full = save_dir_path / save_Ep_name;

    /*检查文件是否存在，如果存在，则直接读取，否则，计算*/
    /*统计一下时间*/
    double time_evalEp;
    std::string workType;
    if (std::filesystem::exists(save_Ep_name_full)) {
        workType = "readEp";
        evalTimeInfoChrono(workType);
        sourceInfo.ElecFieldPrimary.resize(this->totalIndexEdgeNum);
        sourceInfo.ElecFieldSecondary.resize(this->totalIndexEdgeNum);
        Eigen::MatrixXcd EpDm;
        readMatrix(save_Ep_name_full.string(), EpDm);
        sourceInfo.ElecFieldPrimary = EpDm.col(0);
        time_evalEp = evalTimeInfoChrono(workType);
        if(rank==mpiRoot) this->logger->trace("rank {:6d} finish to computeSingleSource  readEp, time {:.6f} s", rank, time_evalEp/1e6);
    }else{
        workType = "computeEp_andWrite";
        evalTimeInfoChrono("evalSystemPrimaryField_MagSource");
        this->evalSystemPrimaryField_MagSource(sourceInfo, false);//第四耗时//优化空间少
        time_evalEp = evalTimeInfoChrono("evalSystemPrimaryField_MagSource");
        if(rank==mpiRoot) this->logger->trace("rank {:6d} finish to computeSingleSource  evalEp, time {:.6f} s", rank, time_evalEp/1e6);
        /*保存Ep*/
        evalTimeInfoChrono("writeEp");
        writeMatrix(save_Ep_name_full.string(), sourceInfo.ElecFieldPrimary.data(), sourceInfo.ElecFieldPrimary.size(), 1);
        time_evalEp = evalTimeInfoChrono("writeEp");
        if(rank==mpiRoot) this->logger->trace("rank {:6d} finish to computeSingleSource writeEp, time {:.6f} s", rank, time_evalEp/1e6);
    }
    return;
}

auto OctreeVFEMmpi::getIE_AEM_RW(const MPI_Comm &comm, AEMSourceInfo &sourceInfo, const std::string &save_dir, const std::string &save_prefix){
    int rank, size, mpiRoot = 0;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &size);
    
    /*检查文件夹是否存在, 不存在则创建*/
    std::filesystem::path save_dir_path(save_dir);
    if (rank==mpiRoot && !std::filesystem::exists(save_dir_path)) std::filesystem::create_directory(save_dir_path);

    /*计算出本文件名字，组合多个信息来生成文件名，避免因为改参数导致文件读写错误*/
    uint32_t IEmatCols = this->unZipSize, IEpxMatRows = this->modelSize;
    std::string save_IE_name   = save_prefix + "_cols_" + std::to_string(IEmatCols) + "_IE.spmtx";
    std::string save_IEpx_name = save_prefix + "_cols_" + std::to_string(IEmatCols) + "_modSize_" + std::to_string(this->modelSize) + "_IEpx.spmtx";
    std::filesystem::path save_IE_name_full   = save_dir_path / save_IE_name;
    std::filesystem::path save_IEpx_name_full = save_dir_path / save_IEpx_name;
    /*检查文件是否存在，如果存在，则直接读取，否则，计算*/
    double eval_IEmatL;
    if(std::filesystem::exists(save_IE_name_full) && std::filesystem::exists(save_IEpx_name_full)){
        evalTimeInfoChrono("readIE");
        auto mmapSPmatrix = std::make_shared<mmapSparseMatrix<COMPLEX128_t>>(save_IE_name_full.string()); /*创建 MMap 对象*/
        auto [IE_mmap, IE_isValid_labdaFunc] = mmapSPmatrix->mmapMatrix(); /*获取安全引用*/
        if(!IE_isValid_labdaFunc()) this->logger->error("rank {:6d} mmapSPmatrix is not valid", rank);
        sourceInfo.matIntgralEquationOfEs = IE_mmap;/*复制到RAM*/
        mmapSPmatrix = std::make_shared<mmapSparseMatrix<COMPLEX128_t>>(save_IEpx_name_full.string()); /*创建 MMap 对象*/
        auto [IEpx_mmap, IEpx_isValid_labdaFunc]  = mmapSPmatrix->mmapMatrix(); /*获取安全引用*/
        if(!IEpx_isValid_labdaFunc()) this->logger->error("rank {:6d} mmapSPmatrix is not valid", rank);
        sourceInfo.matIE_partical_x = IEpx_mmap;/*复制到RAM*/
        eval_IEmatL = evalTimeInfoChrono("readIE");
        if(rank==mpiRoot) this->logger->trace("rank {:6d} finish to computeSingleSource readIE, time {:.6f} s", rank, eval_IEmatL/1e6);
    }else{
        evalTimeInfoChrono("evalIE");
        this->eval_IntegralEquationMatrix(sourceInfo);
        eval_IEmatL = evalTimeInfoChrono("evalIE");
        if(rank==mpiRoot) this->logger->trace("rank {:6d} finish to computeSingleSource evalIE, time {:.6f} s", rank, eval_IEmatL/1e6);
        evalTimeInfoChrono("writeIE");
        auto mmapSPmatrix = std::make_shared<mmapSparseMatrix<COMPLEX128_t>>(); /*创建 MMap 对象*/
        Eigen::Map<Eigen::SparseMatrix<COMPLEX128_t>> IE_ramMap(
            sourceInfo.matIntgralEquationOfEs.rows(), sourceInfo.matIntgralEquationOfEs.cols(),sourceInfo.matIntgralEquationOfEs.nonZeros(),sourceInfo.matIntgralEquationOfEs.outerIndexPtr(),sourceInfo.matIntgralEquationOfEs.innerIndexPtr(),sourceInfo.matIntgralEquationOfEs.valuePtr());
        Eigen::Map<Eigen::SparseMatrix<COMPLEX128_t>> IEpx_ramMap(
            sourceInfo.matIE_partical_x.rows(), sourceInfo.matIE_partical_x.cols(),sourceInfo.matIE_partical_x.nonZeros(),sourceInfo.matIE_partical_x.outerIndexPtr(),sourceInfo.matIE_partical_x.innerIndexPtr(),sourceInfo.matIE_partical_x.valuePtr()
        );
        mmapSPmatrix->write(IE_ramMap, save_IE_name_full.string());
        mmapSPmatrix->write(IEpx_ramMap, save_IEpx_name_full.string());
        eval_IEmatL = evalTimeInfoChrono("writeIE");
        if(rank==mpiRoot) this->logger->trace("rank {:6d} finish to computeSingleSource writeIE, time {:.6f} s", rank, eval_IEmatL/1e6);
    }
    return;
}