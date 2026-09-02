#include "../src/eigenJson.h" 
#include "../src/jsonVFEM.h"  
#include "../src/genDefaultJson.h"

#include <iostream>
#include <fstream>
#include <iomanip>
#include <cassert>
#include <cmath>
#include "../src/Octree.cpp"
#include "../src/OctreeVFEMmpi.cpp"
#include "../src/SMWpp.h"
#include "../src/GeophysicsInversion.h"
#include "../src/PhysicsFDEM.h"
#include <cstdlib> // 包含exit函数所需的头文件


void localWork(VFEMinfo& vfemInfo, std::shared_ptr<PhysicsFDEM<double>>& physicsPtr, const int rank, const int& size, const int& root, MPI_Comm& mpiComm){
    std::string mumps_saveDir = vfemInfo.mumps_saveDir;
    std::string mumps_savePrefix = vfemInfo.mumps_savePrefix;
    while (1){// 其他进程接收任务
        int task;
        MPI_Status status;
        //等待任务
        MPI_Bcast(&task, 1, MPI_INT, root, mpiComm);
        if(rank==1) vfemInfo.log(spdlog::level::info, "子节点[{}]收到任务[{}]", rank, task);
        if (task == -1) {//终止
            break;
        }else if (task == 3) {//同步仿真源和位置参数
            physicsPtr->octreeVFEM.gatherSimulationInfo();
        }else if (task == 4) {//同步模型参数
            physicsPtr->octreeVFEM.gatherModelInfo();
        }else if (task>= SMWpp::MPI_TASK_SHIFT && task < SMWpp::MPI_TASK_SHIFT + SMWpp::MPI_TASK_TYPE_NUM) { //反演协同// 对称矩阵，非对称矩阵
            SMWpp::dispatch_by_concept(task-static_cast<int>(SMWpp::MPI_TASK_SHIFT), mpiComm);
        }else if (task == 2025061601) {//正演观测数据
            physicsPtr->octreeVFEM.simulation_WFEM(mpiComm, mumps_saveDir, mumps_savePrefix);
        }else if (task == 2025061602) {//伴随正演
            physicsPtr->octreeVFEM.genJacobi_WFEM(mpiComm, mumps_saveDir, mumps_savePrefix);
        }else if (task == 20260119) {//伴随正演
            Eigen::VectorXcd residualErrorComplex, gradientMatrixComplex;
            physicsPtr->octreeVFEM.genGradient_WFEM(residualErrorComplex, gradientMatrixComplex, mpiComm, mumps_saveDir, mumps_savePrefix);
        }else if(task==2025062901){//正演
                physicsPtr->octreeVFEM.simulation_AEM(mpiComm, mumps_saveDir, mumps_savePrefix); //正演
        }else if(task==2025062902){
            physicsPtr->octreeVFEM.genJacobi_AEM(mpiComm, mumps_saveDir, mumps_savePrefix); //正演
        }else{
        continue;
        }//end if
    }//end while (1)
};

void genGrid(std::shared_ptr<Grid>& gridPtr, std::vector<std::shared_ptr<Survey>>& sureyPtrs, std::shared_ptr<PhysicsFDEM<double>>& physicsPtr,const bool& argv_runINV, const int& rank, const int& size, const int& root=0){
    Terrine& terrine = gridPtr->terrine_;
    terrine.setLogger(gridPtr->getLogger());
    OctreeVFEMmpi& octree = physicsPtr->octreeVFEM;

    /*地形*/
    terrine.build_dem_from_matrix(terrine.terrineXYZ_);
    double targetBBox[6];
    terrine.getBoundingBox(targetBBox[0], targetBBox[1], targetBBox[2], targetBBox[3], targetBBox[4], targetBBox[5]);
    std::vector<Eigen::MatrixXd> demClouds;
    std::vector<int> depths;
    terrine.getDemClouds(demClouds, depths);

    for(int i=0; i<demClouds.size(); i++){
        if(demClouds[i].size()>0) {
            if(rank==root) gridPtr->log(spdlog::level::info, "生成地形:demClouds[{}] PtNum:{}, Depth:{}, divide...", i, demClouds[i].cols(), depths[i]);
            octree.subdividePoints(demClouds[i].data(), demClouds[i].cols(), depths[i]);
        }
    }
    // octree.subdivideWithMetralFunc(terrine.maxDepth_, terrine.minDepth_, 0.01, targetBBox, 6, terrine);/*terrine 有operator(x,y,z)*/
    /*异常体, 若当前是反演，不需要剖分异常体区域，只需要剖分反演区域*/
    AnomalyType skipType = argv_runINV ? AnomalyType::Anomaly : AnomalyType::InvRegion;
    for(auto anomoly : gridPtr->anomalies_){
        if(anomoly.type_ == skipType) continue;/*若不是当前需要剖分的类型，跳过*/
        octree.subdivideWithMetralFunc(anomoly.maxDepth_, anomoly.minDepth_, 0.01, 
                                    anomoly.range_.data(), anomoly.range_.size(), anomoly, anomoly.maxInnerDepth_);
        if(rank==root) gridPtr->log(spdlog::level::info, "生成异常体: anomoly BBox: {}, Depth:[{},{}], divide...",anomoly.range_, anomoly.minDepth_,anomoly.maxDepth_);
    }   
    
    /*测点*/
    for (auto sureyPtr : sureyPtrs){
        SourceType sourceType = sureyPtr->sourcePtr_->getType();
        if (sourceType != SourceType::AEM_LOOP && sourceType != SourceType::AEM_Dipole){
            std::shared_ptr<Source> sourcePtr = sureyPtr->sourcePtr_->clonePtr();
            int receDepth = gridPtr->getNearDepth(sureyPtr->receivers_.resolution_);
            if(rank==root) gridPtr->log(spdlog::level::info, "加密测点: receivers PtNum:{}, Depth:{}, resolution:{:.2f}, divide...", sureyPtr->receivers_.rec_pos_.cols(), receDepth, sureyPtr->receivers_.resolution_);
            octree.subdividePoints(sureyPtr->receivers_.rec_pos_.data(), sureyPtr->receivers_.rec_pos_.cols(), receDepth);
        }
    }

    octree.subdivideByECcheck(1e-2, gridPtr->grid_maxDepth_, gridPtr->grid_minDepth_);
    octree.subdivideBalanced();

    if(rank==root) gridPtr->log(spdlog::level::info, "设置单元材质: set material...");
    octree.setMetrialWithFunc(
        std::function<double(double,double,double)>(
        [&gridPtr](double x,double y,double z){ 
            return gridPtr->getMaterial(x,y,z); 
        }
    ));
    octree.updateIndex();
}

template <GeophysicsInversion::InversionScalar Scalar>
void setWFEMReceivers(std::shared_ptr<PhysicsFDEM<Scalar>> physics, VFEMinfo& vfemInfo, std::shared_ptr<Survey>& sureyPtr){
    OctreeVFEMmpi& octree = physics->octreeVFEM;
    std::shared_ptr<Grid> gridPtr = vfemInfo.grid_;
    std::shared_ptr<Source> sourcePtr = sureyPtr->sourcePtr_->clonePtr();

    /*频率*/
    std::vector<double> freqs = sourcePtr->getFrequencies();
    int nFreqs = freqs.size();
    Eigen::VectorXd freqsVec(nFreqs);
    for (int i = 0; i < nFreqs; i++) freqsVec(i) = freqs[i];
    Eigen::Map<Eigen::VectorXd> freqsMap(freqsVec.data(), nFreqs);

    /*测点*/
    Eigen::MatrixXd locs;
    sureyPtr->receivers_.getReceiverLocs(locs);

    /*测点类型*/
    Eigen::MatrixXi receFieldsInd;
    sureyPtr->receivers_.getFieldType(receFieldsInd);

    /*set data*/
    octree.setReceLocsWFEM(locs, receFieldsInd);
    octree.setFreqsWFEM(freqsMap);
    
    /*设置到physics 全部单元的背景电导率*/
    octree.setLayered_bgEC(sureyPtr->bgDepth, sureyPtr->bgEC);
    Eigen::VectorXcd bgECvec;
    octree.evalLayered_bgEC(sureyPtr->bgDepth, sureyPtr->bgEC, bgECvec);
    physics->setBgEC_WFEM(bgECvec);
}

bool getWFEMEP(std::shared_ptr<PhysicsFDEM<double>>& physicsPtr, VFEMinfo& vfemInfo, std::shared_ptr<Survey>& sureyPtr, const bool& logEn=false){
    std::shared_ptr<Source> sourcePtr = sureyPtr->sourcePtr_->clonePtr();
    std::shared_ptr<WFEMSource> wfemPtr = std::dynamic_pointer_cast<WFEMSource>(sourcePtr);
    std::string WFEM_Ep_OFilename_ = wfemPtr->getWFEM_Ep_OFilename();
    std::string WFEM_EP_IFilename_ = wfemPtr->getWFEM_Ep_IFilename();
    std::vector<double> freqs = wfemPtr->getFrequencies();
    if(logEn) vfemInfo.log(spdlog::level::info, "(CSEM)写入 棱边信息到:{}", WFEM_Ep_OFilename_);
    physicsPtr->octreeVFEM.write_PrimaryField_WFEM(WFEM_Ep_OFilename_);
    if(logEn) vfemInfo.log(spdlog::level::info, "(CSEM)读取 棱边信息到:{}", WFEM_EP_IFilename_);
    bool ifsuccess = physicsPtr->octreeVFEM.read_PrimaryField_WFEM(physicsPtr->octreeVFEM.matPrimaryFieldWFEM, physicsPtr->octreeVFEM.matSecondaryFieldWFEM, WFEM_EP_IFilename_);
    if (!ifsuccess) {
        if(logEn) vfemInfo.log(spdlog::level::err, "读取WFEM棱边信息失败, 请检查文件路径:{}", WFEM_EP_IFilename_);
        if(logEn) vfemInfo.log(spdlog::level::err, "需要读取的棱边数量：{}, 频率:{},", physicsPtr->octreeVFEM.totalIndexEdgeNum, freqs);
    }else{
        if(logEn) vfemInfo.log(spdlog::level::info, "WFEM棱边信息读取成功");
    }
    return ifsuccess;
}

template <GeophysicsInversion::InversionScalar Scalar>
void setAEMsurvey(std::shared_ptr<PhysicsFDEM<Scalar>> physics, VFEMinfo& vfemInfo, std::shared_ptr<Survey>& sureyPtr){
    OctreeVFEMmpi& octree = physics->octreeVFEM;
    std::shared_ptr<Grid> gridPtr = vfemInfo.grid_;
    std::shared_ptr<Source> sourcePtr = sureyPtr->sourcePtr_->clonePtr();
    std::shared_ptr<AEMDipole> aemSourcePtr = std::dynamic_pointer_cast<AEMDipole>(sourcePtr);

    /*频率*/
    std::vector<double> freqs = sourcePtr->getFrequencies();
    int nFreqs = freqs.size();
    Eigen::VectorXd freqsVec(nFreqs);
    for (int i = 0; i < nFreqs; i++) freqsVec(i) = freqs[i];
    Eigen::Map<Eigen::VectorXd> freqsMap(freqsVec.data(), nFreqs);
    Eigen::VectorXd multi_momentForEachSource(nFreqs), multi_freqsForEachSource(nFreqs);
    multi_momentForEachSource.setOnes();
    multi_freqsForEachSource =freqsVec;

    /*测点*/
    Eigen::MatrixXd multiTarget_Loc,multiSource_Loc, multiSource_Dir, multiTarget_Dir;
    sureyPtr->receivers_.getReceiverLocs(multiTarget_Loc);
    int nPt = multiTarget_Loc.cols();
    Eigen::MatrixXd relativeLoc =aemSourcePtr->relativeLoc;
    multiSource_Loc = relativeLoc.replicate(1, nPt) + multiTarget_Loc;
    
    Eigen::MatrixXi receFieldsInd;
    sureyPtr->receivers_.getFieldType(receFieldsInd);
    multiTarget_Dir = receFieldsInd.block(3,0,3, nPt).cast<double>();/*AEM值会观测到Hx,Hy,Hz*/
    multiSource_Dir = multiTarget_Dir;

    int isMagDipole = 0;
    if (sourcePtr->getType()==SourceType::AEM_Dipole) isMagDipole =1.0;
    Eigen::MatrixXi multiSource_IsMagDipole(1, nPt);
    multiSource_IsMagDipole(0, Eigen::all).setConstant(isMagDipole); //设置为磁偶极子

    Eigen::VectorXd AEM_IEArea = sureyPtr->AEM_IEArea;
    double airEC = aemSourcePtr->getAirEC();
    //==========================================
    octree.setMultiPointInfo(Eigen::Map<Eigen::MatrixXd> (multiSource_Loc.data(), 3, nPt),
                        Eigen::Map<Eigen::MatrixXd> (multiSource_Dir.data(), 3, nPt),
                        Eigen::Map<Eigen::MatrixXd> (multiTarget_Loc.data(), 3, nPt),
                        Eigen::Map<Eigen::MatrixXd> (multiTarget_Dir.data(), 3, nPt),
                        Eigen::Map<Eigen::MatrixXi> (multiSource_IsMagDipole.data(), 1, nPt));
    octree.setInfoForEachSource(Eigen::Map<Eigen::MatrixXd> (multi_momentForEachSource.data(), 1, nFreqs),
                            Eigen::Map<Eigen::MatrixXd> (multi_freqsForEachSource.data(), 1, nFreqs));    
    /*设置分层背景电导率, 计算中会根据测点位置自动选择背景电导率作为背景场介质电导率*/
    octree.setBackgroundEC_Green(airEC);/*设置计算中空气电导率(背景场介质电导率)*/
    octree.setLayered_bgEC(sureyPtr->bgDepth, sureyPtr->bgEC);

    /*设置到physics 全部单元的背景电导率*/
    Eigen::VectorXcd bgECvec;
    octree.evalLayered_bgEC(sureyPtr->bgDepth, sureyPtr->bgEC, bgECvec);
    physics->setBgEC_AEM(bgECvec);

    octree.setIntegralRangeForMultiPoint(AEM_IEArea(0), AEM_IEArea(1), AEM_IEArea(2), AEM_IEArea(3), AEM_IEArea(4), AEM_IEArea(5));
    vfemInfo.log(spdlog::level::info, "AEM_survey, IEArea:{}", AEM_IEArea.transpose());
    vfemInfo.log(spdlog::level::info, "AEM_survey, airEC:{}", airEC);
    vfemInfo.log(spdlog::level::info, "AEM_survey, relativeLoc:{}", relativeLoc.col(0).transpose());
    vfemInfo.log(spdlog::level::info, "AEM_survey, freqs:{}, nPts:{}", multi_freqsForEachSource.transpose(), nPt);
}

void hostSimulation(VFEMinfo& vfemInfo, std::shared_ptr<PhysicsFDEM<double>>& physicsPtr, const int rank, const int& size, const int& root, MPI_Comm& mpiComm){
    vfemInfo.log(spdlog::level::info, "========================================");
    vfemInfo.log(spdlog::level::info, "==========!!!   Forward   !!!===========");
    vfemInfo.log(spdlog::level::info, "========================================");
    OctreeVFEMmpi& octree = physicsPtr->octreeVFEM;
    int cells = octree.totalLeafCellPtr.size(), edges = octree.totalIndexEdgeNum;
    std::string baseInfo = "_C"+std::to_string(cells)+"_E"+std::to_string(edges);
    std::filesystem::path mumpsPath(vfemInfo.mumps_saveDir);

    /*遍历每一个survey,进行正演*/
    for(int sid=0; sid<vfemInfo.surveys_.size(); sid++){
        auto sureyPtr = vfemInfo.surveys_[sid];
        std::string surveyInfo = "survey"+std::to_string(sid);
        std::string mumps_saveDir = (mumpsPath/(surveyInfo+baseInfo)).string();
        std::string mumps_savePrefix = vfemInfo.mumps_savePrefix;
        std::string outObsDataFile = sureyPtr->obsData_Filename_;
        std::shared_ptr<Source> sourcePtr = sureyPtr->sourcePtr_->clonePtr();
        SourceType sourceType = sourcePtr->getType();
        if (sourceType == SourceType::AEM_LOOP || sourceType == SourceType::AEM_Dipole) {
            vfemInfo.log(spdlog::level::info, "设置  AEM 测点信息到物理求解器...");
            setAEMsurvey(physicsPtr, vfemInfo, sureyPtr);
            vfemInfo.log(spdlog::level::info, "AEM同步 观测系统 到全部节点...");
            physicsPtr->octreeVFEM.gatherSimulationInfo();
            vfemInfo.log(spdlog::level::info, "AEM同步 模型信息 到全部节点...");
            physicsPtr->octreeVFEM.gatherModelInfo();
            vfemInfo.log(spdlog::level::info, "AEM仿真开始, 数据写入 {}...", outObsDataFile);
            physicsPtr->octreeVFEM.simulation_AEM(mpiComm, mumps_saveDir, mumps_savePrefix);
            vfemInfo.log(spdlog::level::info, "AEM仿真结束, 数据写入 {}...", outObsDataFile);
            /*本算例用于研究不同的积分方程积分区域(IErange)对二次场计算精度的影响:
              每次仿真把当前参数下的结果增量追加到同一个csv文件*/
            {
                Eigen::Matrix<double, 6, 1> IErange = octree.integralRangeForMultiPoint;
                vfemInfo.log(spdlog::level::info, "AEM仿真数据增量写入开始, 当前积分区域为:{}", IErange.transpose());
                /*文件不存在或为空时先写入表头, 否则直接追加数据行*/
                bool needWriteHead = true;
                if (std::filesystem::exists(outObsDataFile)) {
                    needWriteHead = (std::filesystem::file_size(outObsDataFile) == 0);
                } else {
                    std::filesystem::path parentDir = std::filesystem::path(outObsDataFile).parent_path();
                    if (!parentDir.empty()) std::filesystem::create_directories(parentDir);
                }
                std::ofstream file(outObsDataFile, std::ios::app);
                if (!file.is_open()) {
                    vfemInfo.log(spdlog::level::err, "AEM仿真数据增量写入失败, 无法打开文件:{}", outObsDataFile);
                }else{
                    // file << std::scientific << std::setprecision(16);
                    if (needWriteHead) file <<"IE_XMin,IE_XMax,IE_YMin,IE_YMax,IE_ZMin,IE_ZMax,idFreq,idPt,sFreq,sMomn,sIsMagDipole,sLocX,sLocY,sLocZ,sDirX,sDirY,sDirZ,rLocX,rLocY,rLocZ,rDirX,rDirY,rDirZ,obsHs(A/m)real,obsHs(A/m)imag"<<std::endl;
                    for (uint64_t idFreq = 0; idFreq < octree.multiFreqNum; idFreq++){
                        for (uint64_t idPt = 0; idPt < octree.multiSourceNum; idPt++){
                            uint64_t idData = idFreq*octree.multiSourceNum+idPt;
                            (//用括号把这个长段落括起来作为一个语句
                            file <<IErange(0)<<","<<IErange(1)<<","<<IErange(2)<<","
                                <<IErange(3)<<","<<IErange(4)<<","<<IErange(5)<<","
                                <<idFreq<<","<<idPt<<","
                                <<octree.multi_freqsForEachSource.coeff(idFreq)<<","
                                <<octree.multi_momentForEachSource.coeff(idFreq)<<","
                                <<(bool) octree.multiSource_IsMagDipole.coeff(idPt)<<","
                                <<octree.multiSource_Loc.coeff(0,idPt)<<","
                                <<octree.multiSource_Loc.coeff(1,idPt)<<","
                                <<octree.multiSource_Loc.coeff(2,idPt)<<","
                                <<octree.multiSource_Dir.coeff(0,idPt)<<","
                                <<octree.multiSource_Dir.coeff(1,idPt)<<","
                                <<octree.multiSource_Dir.coeff(2,idPt)<<","
                                <<octree.multiTarget_Loc.coeff(0,idPt)<<","
                                <<octree.multiTarget_Loc.coeff(1,idPt)<<","
                                <<octree.multiTarget_Loc.coeff(2,idPt)<<","
                                <<octree.multiTarget_Dir.coeff(0,idPt)<<","
                                <<octree.multiTarget_Dir.coeff(1,idPt)<<","
                                <<octree.multiTarget_Dir.coeff(2,idPt)<<","
                                <<std::scientific<<std::setprecision(16)/*仅obsHs用高精度科学记数法*/
                                <<octree.yPred.coeff(idData).real()<<","
                                <<octree.yPred.coeff(idData).imag()
                                <<std::defaultfloat<<std::setprecision(6)/*恢复默认格式, 不影响后续输出*/
                                <<std::endl);
                        }
                    }
                    file.close();
                    vfemInfo.log(spdlog::level::info, "AEM仿真数据增量写入成功:{}", outObsDataFile);
                }
            }

        }else{
            std::shared_ptr<WFEMSource> wfemPtr = std::dynamic_pointer_cast<WFEMSource>(sourcePtr);
            std::string WFEM_Ep_OFilename_ = wfemPtr->getWFEM_Ep_OFilename();
            std::string WFEM_EP_IFilename_ = wfemPtr->getWFEM_Ep_IFilename();
            vfemInfo.log(spdlog::level::info, "设置 WFEM 测点信息到物理求解器...");
            setWFEMReceivers(physicsPtr,vfemInfo, sureyPtr);
            vfemInfo.log(spdlog::level::info, "同步 模型信息 到全部节点...");
            physicsPtr->octreeVFEM.gatherModelInfo();
            if (getWFEMEP(physicsPtr, vfemInfo, sureyPtr)) {
                vfemInfo.log(spdlog::level::info, "WFEM棱边信息读取成功, 开始正演(simulation_WFEM)...");
                vfemInfo.log(spdlog::level::info, "mumps缓存目录:{},前缀{}",mumps_saveDir,mumps_savePrefix);
                vfemInfo.log(spdlog::level::info, "开始仿真, 写入数据到:{}...", outObsDataFile);
                physicsPtr->octreeVFEM.simulation_WFEM(mpiComm, mumps_saveDir, mumps_savePrefix);
                vfemInfo.log(spdlog::level::info, "写入仿真数据到:{}...", outObsDataFile);
                physicsPtr->octreeVFEM.write_yPreds_WFEM(outObsDataFile);
                vfemInfo.log(spdlog::level::info, "WFEM仿真数据写入成功.退出...");
            }
        }
    }//for sureyPtr
}


void hostInversion(VFEMinfo& vfemInfo, std::shared_ptr<PhysicsFDEM<double>>& physicsPtr, const int rank, const int& size, const int& root, MPI_Comm& mpiComm){
    vfemInfo.log(spdlog::level::info, "========================================");
    vfemInfo.log(spdlog::level::info, "=========!!!   Inversion   !!!==========");
    vfemInfo.log(spdlog::level::info, "========================================");
    /*获取一些基本的信息*/
    std::shared_ptr<Grid> gridPtr = vfemInfo.grid_;
    OctreeVFEMmpi& octree = physicsPtr->octreeVFEM;
    std::string mumps_saveDir = vfemInfo.mumps_saveDir;
    std::string mumps_savePrefix = vfemInfo.mumps_savePrefix;
    std::vector<std::shared_ptr<Survey>> surveys = vfemInfo.surveys_;


    /*设置正则化算法*/
    auto smoothRegPtr = std::make_shared<RegularizationFDEM<double>>();
    smoothRegPtr->set_logger(vfemInfo.getLogger());

    /*设置 反演算法*/
    // GeophysicsInversion::LBFGS<double> geo_inversion(physicsPtr, smoothRegPtr);
    // geo_inversion.memorySize = 20;
    GeophysicsInversion::GaussNewtonInverter<double> geo_inversion(physicsPtr, smoothRegPtr);
    geo_inversion.set_logger(vfemInfo.getLogger());

    /*配置参数*/
    GeophysicsInversion::InversionConfig<double> config;
    auto configPtr = std::make_shared<GeophysicsInversion::InversionConfig<double>>();

    //读取数据
    std::vector<Eigen::VectorXcd> yObsVec;
    std::vector<double> WyRatios;
    Eigen::VectorXcd yObsTemp;
    int configDataSize = 0;
    for (int sid = 0; sid < surveys.size(); sid++) {
        auto surveyPtr = surveys[sid];
        vfemInfo.log(spdlog::level::info, "读取反演数据:{}...", surveyPtr->obsData_Filename_);
        WyRatios.push_back(1.0/surveyPtr->WyRatio);
        SourceType sourceType = surveyPtr->sourcePtr_->getType();
        if (sourceType != SourceType::AEM_LOOP && sourceType != SourceType::AEM_Dipole) { //CSEM
            physicsPtr->octreeVFEM.read_yObs_WFEM(yObsTemp, surveyPtr->obsData_Filename_);//读取一些信息
            yObsVec.push_back(yObsTemp);
            configDataSize += yObsTemp.size();
            vfemInfo.log(spdlog::level::info, "读取观测数据成功, size:{}, filename:{}", yObsTemp.size(), surveyPtr->obsData_Filename_);
            if (!getWFEMEP(physicsPtr, vfemInfo, surveyPtr, true)) return;
            /*设置到physics 全部单元的背景电导率*/
            octree.setLayered_bgEC(surveyPtr->bgDepth, surveyPtr->bgEC);
            Eigen::VectorXcd bgECvec;
            octree.evalLayered_bgEC(surveyPtr->bgDepth, surveyPtr->bgEC, bgECvec);
            vfemInfo.log(spdlog::level::info, "设置WFEM背景电导率(size:{})到物理求解器...", bgECvec.size());
            physicsPtr->setBgEC_WFEM(bgECvec);
        }else{
            physicsPtr->octreeVFEM.readObsData(surveyPtr->obsData_Filename_);
            yObsTemp = physicsPtr->octreeVFEM.yObs;
            yObsVec.push_back(yObsTemp);
            configDataSize += yObsTemp.size();
            vfemInfo.log(spdlog::level::info, "读取观测数据成功, size:{}, filename:{}", yObsTemp.size(), surveyPtr->obsData_Filename_);
            /*如果多次出现AEM, 会覆盖*/
            double AirEC=1e-6;
            if (sourceType == SourceType::AEM_LOOP) AirEC = std::dynamic_pointer_cast<AEMLoop>(surveyPtr->sourcePtr_)->getAirEC();
            if (sourceType == SourceType::AEM_Dipole) AirEC = std::dynamic_pointer_cast<AEMDipole>(surveyPtr->sourcePtr_)->getAirEC();
            vfemInfo.log(spdlog::level::info, "(AEM)AirEC:{:.2e}, IE积分区域:[{}~{},{}~{}, {}~{}]", AirEC, surveyPtr->AEM_IEArea[0], surveyPtr->AEM_IEArea[1], surveyPtr->AEM_IEArea[2], surveyPtr->AEM_IEArea[3], surveyPtr->AEM_IEArea[4], surveyPtr->AEM_IEArea[5]);
            physicsPtr->octreeVFEM.setIntegralRangeForMultiPoint(surveyPtr->AEM_IEArea[0], surveyPtr->AEM_IEArea[1], surveyPtr->AEM_IEArea[2], surveyPtr->AEM_IEArea[3], surveyPtr->AEM_IEArea[4], surveyPtr->AEM_IEArea[5]);
            physicsPtr->octreeVFEM.setBackgroundEC_Green(AirEC);
        
            /*设置分层背景电导率, 计算中会根据测点位置自动选择背景电导率作为背景场介质电导率*/
            octree.setBackgroundEC_Green(AirEC);/*设置计算中空气电导率(背景场介质电导率)*/
            octree.setLayered_bgEC(surveyPtr->bgDepth, surveyPtr->bgEC);
            physicsPtr->octreeVFEM.gatherSimulationInfo();
            /*设置到physics 全部单元的背景电导率*/
            Eigen::VectorXcd bgECvec;
            octree.evalLayered_bgEC(surveyPtr->bgDepth, surveyPtr->bgEC, bgECvec);
            vfemInfo.log(spdlog::level::info, "设置AEM背景电导率(size:{})到物理求解器...", bgECvec.size());
            physicsPtr->setBgEC_AEM(bgECvec);
            
        }
    }
    /*设置观测数据, y1.r, y1.i, y2.r, y2.i,....*/
    configPtr->observations.resize(configDataSize*2);
    Eigen::VectorXd WyVecReal(configDataSize*2);
    Eigen::VectorXcd yobsZ(configDataSize), WyVecZ(configDataSize);
    int startID=0, dataSize;
    
    for (int sid = 0; sid < surveys.size(); sid++) {
        yobsZ.segment(startID, yObsVec[sid].size()) = yObsVec[sid];
        WyVecZ.segment(startID, yObsVec[sid].size()) = WyRatios[sid]/yObsVec[sid].array();
        startID += yObsVec[sid].size();
    }
    configPtr->observations.segment(0, configDataSize) = yobsZ.real();
    configPtr->observations.segment(configDataSize, configDataSize) = yobsZ.imag();
    WyVecReal.segment(0, configDataSize) = WyVecZ.real();
    WyVecReal.segment(configDataSize, configDataSize) = WyVecZ.imag();
    configPtr->observationWeights = WyVecReal.matrix().asDiagonal();
    
    /*设置反演的输出vtk*/
    std::string invVtkFile = gridPtr->grid_Filename_.substr(0, gridPtr->grid_Filename_.find_last_of('.')) + "_inv.vtk";
    strcpy(physicsPtr->octreeVFEM.invVtkFile, invVtkFile.c_str());
    vfemInfo.log(spdlog::level::info, "反演结果输出到:{}...", invVtkFile);

    /*设置重建数据*/
    vfemInfo.log(spdlog::level::info, "重建数据设置(暂时这样)...{}", surveys[0]->recData_Filename_);
    physicsPtr->octreeVFEM.setObsDataFilename(surveys[0]->recData_Filename_);

    /*开始反演*/
    //设置电导率变化范围（）必须首先，初始模型和参考模型会根据这两个值改变
    double invECmax=1.0, invECmin=1e-3,invInitEC=0.0;
    std::vector<double> invInitECVec;
    for (auto surveyPtr : surveys) {
        invECmax = surveyPtr->invECmax>invECmax?surveyPtr->invECmax:invECmax;
        invECmin = surveyPtr->invECmin<invECmin?surveyPtr->invECmin:invECmin;
        invInitECVec.push_back(surveyPtr->invInitEC);
        invInitEC += surveyPtr->invInitEC;
    }
    invInitEC /= invInitECVec.size();
    physicsPtr->octreeVFEM.setECrange(invECmax, invECmin);
    vfemInfo.log(spdlog::level::info, "反演电导率范围:[{:.2e}~{:.2e}], 初始电导率:{:.2e}", invECmin, invECmax, invInitEC);
    
    Eigen::MatrixXcd XRef, XInit;
    Eigen::VectorXcd XReal, XOut;
    Eigen::VectorXd logXinit, logXref;
    XRef  = invInitEC*Eigen::MatrixXcd::Ones(physicsPtr->octreeVFEM.modelSize, 1); //设置参考模型,
    XInit = 1.001*invInitEC*Eigen::MatrixXcd::Ones(physicsPtr->octreeVFEM.modelSize, 1); //设置初始模型
    logXinit = physicsPtr->octreeVFEM.EC2lnEC(XInit).real(); //这是反演中使用的模型
    logXref = physicsPtr->octreeVFEM.EC2lnEC(XRef).real(); //这是反演中使用的模型
    double configModSize = physicsPtr->octreeVFEM.modelSize;// 辅助变量
    configPtr->initialModel = logXinit;
    
    /*设置重建数据*/
    // physicsPtr->octreeVFEM.setObsDataFilename(sureyPtr->recData_Filename_);
    /*参考模型，正则化因子*/
    configPtr->modelRefs.push_back(logXref);
    configPtr->modelRefs.push_back(logXref);
    configPtr->modelRefs.push_back(logXref);
    configPtr->modelRefs.push_back(logXref);
    configPtr->lambdas = Eigen::Vector4d(1e1, 1e1, 1e1, 1e1);
    physicsPtr->octreeVFEM.genConstraintWm(configPtr->modelConstraints);
    geo_inversion.setConfigure(configPtr);

    /*开始反演*/
    vfemInfo.log(spdlog::level::info, "开始反演...");
    geo_inversion.iterationLoop(vfemInfo.workSpace_);
    vfemInfo.log(spdlog::level::info, "反演结束...");
}


int main (int argc, char *argv[]) {
    int rank, size,root = 0;/*初始化 MPI*/
    MPI_Comm mpiComm = MPI_COMM_WORLD;
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(mpiComm, &rank);
    MPI_Comm_size(mpiComm, &size);

    /*解析输入参数是正演还是反演*/
    std::string loadJson = "Default___";
    bool argv_runINV =false;//是否进行反演
    bool invGridEnabled=false;
    bool genDefaultJson = false;
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--inv" || std::string(argv[i]) == "--INV" 
        || std::string(argv[i]) == "-inv" || std::string(argv[i]) == "-INV") {
            argv_runINV = true;}
        if (std::string(argv[i]) == "-json" || std::string(argv[i]) == "-Json"){
            loadJson = std::string(argv[i+1]);
        }
        if (std::string(argv[i]) == "--genDefaultJson" 
            || std::string(argv[i]) == "--GENDEFAULTJSON") genDefaultJson = true;
        if (std::string(argv[i]) == "--invGridEnabled" 
            || std::string(argv[i]) == "--INVGRIDENABLED") invGridEnabled = true;
            
    }
    
    /*获取json路径*/
    // std::cout<<"loadJson: "<<loadJson<<std::endl;
    char chPtr[1024];
    if(rank==0){
        if(loadJson=="Default___" && genDefaultJson) loadJson = genDefaultJointInfo("./workspace/phd_ch4_01");
        strcpy(chPtr, loadJson.c_str());
        MPI_Bcast(chPtr, 1024, MPI_CHAR, 0, mpiComm);//广播路径
    }else{
        MPI_Bcast(chPtr, 1024, MPI_CHAR, 0, mpiComm);//广播路径
        loadJson = std::string(chPtr);
    }
    // std::cout<<"loadJson2: "<<loadJson<<std::endl;
    /*读取json*/
    nlohmann::json j;
    std::ifstream i(loadJson);
    i >> j;
    i.close();
    VFEMinfo vfemInfo = j;
    vfemInfo.initLogger();
    if(rank==root) vfemInfo.logInfomation();

    if (genDefaultJson || loadJson=="Default___") {
        MPI_Finalize();
        if(rank==root && genDefaultJson) vfemInfo.log(spdlog::level::info, "finished genDefaultJson, please check ./workspace/phd_ch4_01");
        if(rank==root && loadJson=="Default___") vfemInfo.log(spdlog::level::info, "please input json path or set '--genDefaultJson' to generate default json");
        return 0;}

    std::shared_ptr<Grid> gridPtr = vfemInfo.grid_;
    std::vector<std::shared_ptr<Survey>> surveyPtrs = vfemInfo.surveys_;
    std::vector<int> surveyWorkType;

    bool AEM_enable = false; bool WFEM_enable = false;
    for(int i=0;i<surveyPtrs.size();i++){
        auto surveyPtr = surveyPtrs[i];
        SourceType sourceType = surveyPtr->sourcePtr_->getType();
        if (sourceType == SourceType::AEM_LOOP || sourceType == SourceType::AEM_Dipole) {
            surveyWorkType.push_back(0);
            AEM_enable = true;
        }else{
            surveyWorkType.push_back(1);
            WFEM_enable = true;
        }
        if(rank==root) vfemInfo.log(spdlog::level::info, "survey[{}], 源工作方式：{}, 工作模式：{}", i, Source::getTypeName(sourceType), surveyWorkType[i]==0?"AEM":"WFEM");
    }
    
    /*grid*/
    vec3 halfSize(gridPtr->grid_halfSize_(0), gridPtr->grid_halfSize_(1), gridPtr->grid_halfSize_(2));
    vec3 center(gridPtr->grid_origin_(0), gridPtr->grid_origin_(1), gridPtr->grid_origin_(2));
    auto physicsPtr = std::make_shared<PhysicsFDEM<double>>(center, 1e-6, halfSize, gridPtr->grid_maxDepth_, gridPtr->grid_minDepth_);
    physicsPtr->set_logger(vfemInfo.getLogger());
    physicsPtr->octreeVFEM.logger = vfemInfo.getLogger();
    physicsPtr->setMPIComm(mpiComm); /*设置工作模式不在这里，因为可能有多个工作模式，0：AEM，1：WFEM*/

    
    int worktype = 20260213;
    if (AEM_enable && WFEM_enable){
        worktype = 20260213;
    }else if (AEM_enable){
        worktype = 0;
    }else{
        worktype = 1;
    }
    physicsPtr->setWorkType(worktype);//设置工作模式，0：AEM，1：WFEM
    if (rank == root) vfemInfo.log(spdlog::level::info, "工作模式：{}", worktype==20260213?"AEM+WFEM":(worktype==0?"AEM":"WFEM"));

    // /*定义反演区域*/
    double mayMods[6]={1e20,-1e20,1e20,-1e20,1e20,-1e20};
    for (int i=0;i<surveyPtrs.size();i++){
        auto sureyPtr = surveyPtrs[i];
        if(sureyPtr->inv_modRegion_[0]<mayMods[0]) mayMods[0] = sureyPtr->inv_modRegion_[0];
        if(sureyPtr->inv_modRegion_[1]>mayMods[1])  mayMods[1] = sureyPtr->inv_modRegion_[1];
        if(sureyPtr->inv_modRegion_[2]<mayMods[2])  mayMods[2] = sureyPtr->inv_modRegion_[2];
        if(sureyPtr->inv_modRegion_[3]>mayMods[3])  mayMods[3] = sureyPtr->inv_modRegion_[3];
        if(sureyPtr->inv_modRegion_[4]<mayMods[4])  mayMods[4] = sureyPtr->inv_modRegion_[4];
        if(sureyPtr->inv_modRegion_[5]>mayMods[5])  mayMods[5] = sureyPtr->inv_modRegion_[5];
    }
    if(rank==root) vfemInfo.log(spdlog::level::info, "反演区域：[{:.1f}~{:.1f}, {:.1f}~{:.1f}, {:.1f}~{:.1f}]", mayMods[0], mayMods[1], mayMods[2], mayMods[3], mayMods[4], mayMods[5]);
    auto isCellModel = [&mayMods](double x, double y, double z) -> bool {
        if(x>mayMods[0] && x<mayMods[1] && y>mayMods[2] && y<mayMods[3] && z>mayMods[4] && z<mayMods[5]) return true;
        return false;
    };

    /*生成网格*/
    if(rank==root) vfemInfo.log(spdlog::level::info, "生成网格...");
    if(invGridEnabled){
        genGrid(gridPtr, surveyPtrs, physicsPtr, true, rank, size, root);
    }else{
        genGrid(gridPtr, surveyPtrs, physicsPtr, argv_runINV, rank, size, root);
    }
    if (rank == root) { // output octree
        physicsPtr->octreeVFEM.toVTKFile(gridPtr->grid_Filename_.c_str());
        vfemInfo.log(spdlog::level::info, "outGrid is:{}", gridPtr->grid_Filename_);
    }//endif

    // /*从网格信息中获取MUMPS的一些信息*/
    int cells = physicsPtr->octreeVFEM.totalLeafCellPtr.size(), edges = physicsPtr->octreeVFEM.totalIndexEdgeNum;
    std::string baseInfo = "MUMPS_" + std::to_string(size)+"_C_"+std::to_string(cells)+"_E_"+std::to_string(edges);
    std::filesystem::path mumpsPath(vfemInfo.mumps_saveDir);
    std::string mumps_saveDir = (mumpsPath/baseInfo).string();
    std::string mumps_prefix = vfemInfo.mumps_savePrefix;
    physicsPtr->setMUMPSPath(mumps_saveDir, mumps_prefix);

    // /*设置模型参数矢量*/
    physicsPtr->octreeVFEM.updateMaterialsFromCells(isCellModel);//设置模型参数矢量
    if (rank==root) vfemInfo.log(spdlog::level::info, "从网格中更新模型参数到矢量..., size:{}", physicsPtr->octreeVFEM.modelSize);


    /*分工*/
    if (rank!=root) {
        localWork(vfemInfo, physicsPtr, rank, size, root, mpiComm);
    }else if (!argv_runINV){
        hostSimulation(vfemInfo, physicsPtr, rank, size, root, mpiComm);
    }else{
        // hostSimulation(vfemInfo, physicsPtr, rank, size, root, mpiComm);
        hostInversion(vfemInfo, physicsPtr, rank, size, root, mpiComm);
    }
    int task=-1;
    if (rank==root) MPI_Bcast(&task, 1, MPI_INT, root, mpiComm);
    if (rank==1) vfemInfo.log(spdlog::level::info, "rank[{}], finished!", rank);
    MPI_Finalize();
    if (rank==root) vfemInfo.log(spdlog::level::info, "finished!");
    return 0;
}