
auto OctreeVFEMmpi::getEp_AEM_RW(const MPI_Comm &comm, AEMSourceInfo &sourceInfo, const std::string &save_prefix, const std::string &save_dir)
{
    assert(this->totalIndexEdgeNum>0 && "totalIndexEdgeNum must be larger than 0");
    assert(this->edgeIndexZip.size()==this->totalIndexEdgeNum && "edgeIndexZip.size() must be equal to totalIndexEdgeNum");
    int rank, mpiRoot = 0;
    MPI_Comm_rank(comm, &rank);
    /*检查文件夹是否存在, 不存在则创建*/
    std::filesystem::path save_dir_path(save_dir);
    if (rank==mpiRoot && !std::filesystem::exists(save_dir_path)) std::filesystem::create_directories(save_dir_path);

    /*计算出本文件名字，组合多个信息来生成文件名，避免因为改参数导致文件读写错误*/
    int EpSize = this->totalIndexEdgeNum;
    std::string save_Ep_name = save_prefix + "_size"+ std::to_string(EpSize) + "_EpDm.mtx";
    std::filesystem::path save_Ep_name_full = save_dir_path / save_Ep_name;

    /*检查文件是否存在，如果存在，则直接读取，否则，计算*/
    if (std::filesystem::exists(save_Ep_name_full)) {
        sourceInfo.ElecFieldPrimary.resize(this->totalIndexEdgeNum);
        sourceInfo.ElecFieldSecondary.resize(this->totalIndexEdgeNum);
        Eigen::MatrixXcd EpDm;
        readMatrix(save_Ep_name_full.string(), EpDm);
        sourceInfo.ElecFieldPrimary = EpDm.col(0);
    }else{
        this->evalSystemPrimaryField_MagSource(sourceInfo, false);//第四耗时//优化空间少
        writeMatrix(save_Ep_name_full.string(), sourceInfo.ElecFieldPrimary.data(), sourceInfo.ElecFieldPrimary.size(), 1);/*保存Ep*/
    }
    return;
}

auto OctreeVFEMmpi::getIE_AEM_RW(const MPI_Comm &comm, AEMSourceInfo &sourceInfo, const std::string &save_prefix, const std::string &save_dir){    
    /*检查文件夹是否存在, 不存在则创建*/
    int rank, mpiRoot = 0;
    MPI_Comm_rank(comm, &rank);
    std::filesystem::path save_dir_path(save_dir);
    if (rank==mpiRoot && !std::filesystem::exists(save_dir_path)) std::filesystem::create_directories(save_dir_path);
    /*计算出本文件名字，组合多个信息来生成文件名，避免因为改参数导致文件读写错误*/
    uint32_t IEmatCols = this->unZipSize, IEpxMatRows = this->modelSize;
    std::string save_IE_name   = save_prefix + "_cols_" + std::to_string(IEmatCols) + "_IE.spmtx";
    std::string save_IEpx_name = save_prefix + "_cols_" + std::to_string(IEmatCols) + "_modSize_" + std::to_string(this->modelSize) + "_IEpx.spmtx";
    std::filesystem::path save_IE_name_full   = save_dir_path / save_IE_name;
    std::filesystem::path save_IEpx_name_full = save_dir_path / save_IEpx_name;
    /*检查文件是否存在，如果存在，则直接读取，否则，计算*/
    if(std::filesystem::exists(save_IE_name_full) && std::filesystem::exists(save_IEpx_name_full)){
        if(rank==mpiRoot) this->logger->trace("读取已存在的积分方程矩阵...");
        auto mmapSPmatrix = std::make_shared<mmapSparseMatrix<COMPLEX128_t>>(save_IE_name_full.string()); /*创建 MMap 对象*/
        auto [IE_mmap, IE_isValid_labdaFunc] = mmapSPmatrix->mmapMatrix(); /*获取安全引用*/
        if(!IE_isValid_labdaFunc()) this->logger->error("getIE_AEM_RW: mmapSPmatrix IE_mmap  is not valid");
        
        evalTimeInfoChrono("copy_IE");
        sourceInfo.matIntgralEquationOfEs = IE_mmap;/*复制到RAM*/
        double timeCopyIE = evalTimeInfoChrono("copy_IE");
        
        mmapSPmatrix = std::make_shared<mmapSparseMatrix<COMPLEX128_t>>(save_IEpx_name_full.string()); /*创建 MMap 对象*/
        auto [IEpx_mmap, IEpx_isValid_labdaFunc]  = mmapSPmatrix->mmapMatrix(); /*获取安全引用*/
        if(!IEpx_isValid_labdaFunc()) this->logger->error("getIE_AEM_RW: mmapSPmatrix IEpx_mmap is not valid");
        
        evalTimeInfoChrono("copy_IEpx");
        sourceInfo.matIE_partical_x = IEpx_mmap;/*复制到RAM*/
        double timeCopyIEpx = evalTimeInfoChrono("copy_IEpx");
        if(rank==mpiRoot) this->logger->trace("mmap 读取积分方程矩阵, copy IE: {:.3f}s, copy IEpx: {:.3f}s, 共计: {:.3f}s", timeCopyIE/1e6, timeCopyIEpx/1e6,(timeCopyIE+timeCopyIEpx)/1e6);

    }else{
        if(rank==mpiRoot) this->logger->trace("计算积分方程矩阵...");
        this->eval_IntegralEquationMatrix(sourceInfo);
        auto mmapSPmatrix = std::make_shared<mmapSparseMatrix<COMPLEX128_t>>(); /*创建 MMap 对象*/
        Eigen::Map<Eigen::SparseMatrix<COMPLEX128_t>> IE_ramMap(
            sourceInfo.matIntgralEquationOfEs.rows(), sourceInfo.matIntgralEquationOfEs.cols(),sourceInfo.matIntgralEquationOfEs.nonZeros(),sourceInfo.matIntgralEquationOfEs.outerIndexPtr(),sourceInfo.matIntgralEquationOfEs.innerIndexPtr(),sourceInfo.matIntgralEquationOfEs.valuePtr());
        Eigen::Map<Eigen::SparseMatrix<COMPLEX128_t>> IEpx_ramMap(
            sourceInfo.matIE_partical_x.rows(), sourceInfo.matIE_partical_x.cols(),sourceInfo.matIE_partical_x.nonZeros(),sourceInfo.matIE_partical_x.outerIndexPtr(),sourceInfo.matIE_partical_x.innerIndexPtr(),sourceInfo.matIE_partical_x.valuePtr()
        );
        mmapSPmatrix->write(IE_ramMap, save_IE_name_full.string());
        mmapSPmatrix->write(IEpx_ramMap, save_IEpx_name_full.string());
    }
    return;
}