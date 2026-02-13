#include "../src/eigenJson.h" 
#include "../src/jsonVFEM.h"  
#include "../src/genDefaultJson.h"

#include <iostream>
#include <fstream>
#include <cassert>
#include <cmath>
#include "../src/Octree.cpp"
#include "../src/OctreeVFEMmpi.cpp"
#include "../src/SMWpp.h"
#include "../src/GeophysicsInversion.h"
#include "../src/PhysicsFDEM.h"
#include <cstdlib> // 包含exit函数所需的头文件

void genGrid(std::shared_ptr<Grid>& gridPtr, std::shared_ptr<Survey>& sureyPtr, std::shared_ptr<PhysicsFDEM<double>>& physicsPtr,const bool& argv_runINV, const int& rank, const int& size, const int& root=0){
    Terrine& terrine = gridPtr->terrine_;
    terrine.setLogger(gridPtr->getLogger());
    std::shared_ptr<Source> sourcePtr = sureyPtr->sourcePtr_->clonePtr();
    SourceType sourceType = sourcePtr->getType();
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

    double xmin = -800, dx = 40;
    double ymin = -800, dy = 40;
    int nx = 41, ny = 41;
    Eigen::MatrixXd xyz(3,nx*ny);
    /*用sin(xy)函数生成地形数据*/
    for (int i = 0; i < nx; i++) {
        double y = ymin + i*dy;
        for (int j = 0; j < ny; j++) {
            double x = xmin + j*dx;
            double r = std::sqrt(x*x+y*y);
            xyz(0,i*ny+j) = x;
            xyz(1,i*ny+j) = y;
            xyz(2,i*ny+j) = 0.0*std::cos(r/100.0)*std::exp(-r/1000.0)+0.01;
        }
    }
    octree.subdividePoints(xyz.data(), xyz.cols(), 8);

    // octree.subdivideWithMetralFunc(terrine.maxDepth_, terrine.minDepth_, 0.01, targetBBox, 6, terrine);/*terrine 有operator(x,y,z)*/
    /*异常体, 若当前是反演，不需要剖分异常体区域，只需要剖分反演区域*/
    AnomalyType divideType = argv_runINV ? AnomalyType::InvRegion : AnomalyType::Anomaly;
    for(auto anomoly : gridPtr->anomalies_){
        if(anomoly.type_ != divideType) continue;/*若不是当前需要剖分的类型，跳过*/
        octree.subdivideWithMetralFunc(anomoly.maxDepth_, anomoly.minDepth_, 0.01, 
                                    anomoly.range_.data(), anomoly.range_.size(), anomoly, anomoly.maxInnerDepth_);
        if(rank==root) gridPtr->log(spdlog::level::info, "生成异常体: anomoly BBox: {}, Depth:[{},{}], divide...",anomoly.range_, anomoly.minDepth_,anomoly.maxDepth_);
    }
    /*测点*/
    if (sourceType != SourceType::AEM_LOOP && sourceType != SourceType::AEM_Dipole){
        int receDepth = gridPtr->getNearDepth(sureyPtr->receivers_.resolution_);
        if(rank==root) gridPtr->log(spdlog::level::info, "加密测点: receivers PtNum:{}, Depth:{}, resolution:{:.2f}, divide...", sureyPtr->receivers_.rec_pos_.cols(), receDepth, sureyPtr->receivers_.resolution_);
        octree.subdividePoints(sureyPtr->receivers_.rec_pos_.data(), sureyPtr->receivers_.rec_pos_.cols(), receDepth);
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


void localWork(VFEMinfo& vfemInfo, std::shared_ptr<PhysicsFDEM<double>>& physicsPtr, const int rank, const int& size, const int& root, MPI_Comm& mpiComm){
    std::string mumps_saveDir = vfemInfo.mumps_saveDir;
    std::string mumps_savePrefix = vfemInfo.mumps_savePrefix;
    while (1){// 其他进程接收任务
        int task;
        MPI_Status status;
        //等待任务
        MPI_Bcast(&task, 1, MPI_INT, root, mpiComm);
        if(rank==1) vfemInfo.log(spdlog::level::info, "子节点[{}]收到任务[{}]", rank, task);
        if (task == 1 || task==2) {//run 并行任务
            bool isEvalAdjoint = (task == 2);
            physicsPtr->octreeVFEM.simulation_WFEM(mpiComm, isEvalAdjoint);
        }else if (task == -1) {//终止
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



template <GeophysicsInversion::InversionScalar Scalar>
void setWFEMReceivers(std::shared_ptr<PhysicsFDEM<Scalar>> physics, VFEMinfo& vfemInfo){
    OctreeVFEMmpi& octree = physics->octreeVFEM;
    std::shared_ptr<Grid> gridPtr = vfemInfo.grid_;
    std::shared_ptr<Survey> sureyPtr = vfemInfo.survey_;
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
    /*AEM*/
    // octree.setBackgroundEC_Green(1e-6);
    // octree.setIntegralRangeForMultiPoint(-300, 300, -300, 300, 0, 500);//x_min, x_max, y_min, y_max, z_min, z_max
}

template <GeophysicsInversion::InversionScalar Scalar>
void setAEMsurvey(std::shared_ptr<PhysicsFDEM<Scalar>> physics, VFEMinfo& vfemInfo){
    OctreeVFEMmpi& octree = physics->octreeVFEM;
    std::shared_ptr<Grid> gridPtr = vfemInfo.grid_;
    std::shared_ptr<Survey> sureyPtr = vfemInfo.survey_;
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
    octree.setBackgroundEC_Green(airEC);/*设置计算中空气电导率*/
    octree.setIntegralRangeForMultiPoint(AEM_IEArea(0), AEM_IEArea(1), AEM_IEArea(2), AEM_IEArea(3), AEM_IEArea(4), AEM_IEArea(5));
    vfemInfo.log(spdlog::level::info, "AEM_survey, IEArea:{}", AEM_IEArea.transpose());
    vfemInfo.log(spdlog::level::info, "AEM_survey, airEC:{}", airEC);
    vfemInfo.log(spdlog::level::info, "AEM_survey, relativeLoc:{}", relativeLoc.col(0).transpose());
    vfemInfo.log(spdlog::level::info, "AEM_survey, freqs:{}, nPts:{}", multi_freqsForEachSource.transpose(), nPt);
}



bool getWFEMEP(std::shared_ptr<PhysicsFDEM<double>>& physicsPtr, VFEMinfo& vfemInfo){
    std::shared_ptr<Source> sourcePtr = vfemInfo.survey_->sourcePtr_->clonePtr();
    std::shared_ptr<WFEMSource> wfemPtr = std::dynamic_pointer_cast<WFEMSource>(sourcePtr);
    std::string WFEM_Ep_OFilename_ = wfemPtr->getWFEM_Ep_OFilename();
    std::string WFEM_EP_IFilename_ = wfemPtr->getWFEM_Ep_IFilename();
    std::vector<double> freqs = wfemPtr->getFrequencies();
    vfemInfo.log(spdlog::level::info, "(CSEM)写入 棱边信息到:{}", WFEM_Ep_OFilename_);
    physicsPtr->octreeVFEM.write_PrimaryField_WFEM(WFEM_Ep_OFilename_);
    vfemInfo.log(spdlog::level::info, "(CSEM)读取 棱边信息到:{}", WFEM_EP_IFilename_);
    bool ifsuccess = physicsPtr->octreeVFEM.read_PrimaryField_WFEM(physicsPtr->octreeVFEM.matPrimaryFieldWFEM, physicsPtr->octreeVFEM.matSecondaryFieldWFEM, WFEM_EP_IFilename_);
    if (!ifsuccess) {
        vfemInfo.log(spdlog::level::err, "读取WFEM棱边信息失败, 请检查文件路径:{}", WFEM_EP_IFilename_);
        vfemInfo.log(spdlog::level::err, "需要读取的棱边数量：{}, 频率:{},", physicsPtr->octreeVFEM.totalIndexEdgeNum, freqs);
    }else{
        vfemInfo.log(spdlog::level::info, "WFEM棱边信息读取成功");
    }
    return ifsuccess;
}

void hostSimulation(VFEMinfo& vfemInfo, std::shared_ptr<PhysicsFDEM<double>>& physicsPtr, const int rank, const int& size, const int& root, MPI_Comm& mpiComm){
    vfemInfo.log(spdlog::level::info, "========================================");
    vfemInfo.log(spdlog::level::info, "==========!!!   Forward   !!!===========");
    vfemInfo.log(spdlog::level::info, "========================================");
    std::shared_ptr<Survey> sureyPtr = vfemInfo.survey_;
    std::shared_ptr<Source> sourcePtr = sureyPtr->sourcePtr_->clonePtr();
    OctreeVFEMmpi& octree = physicsPtr->octreeVFEM;

    SourceType sourceType = sourcePtr->getType();
    int cells = octree.totalLeafCellPtr.size(), edges = octree.totalIndexEdgeNum;
    std::string baseInfo = "cell"+std::to_string(cells)+"_edge"+std::to_string(edges);
    std::filesystem::path mumpsPath(vfemInfo.mumps_saveDir);
    std::string mumps_saveDir = (mumpsPath/baseInfo).string();
    std::string mumps_savePrefix = vfemInfo.mumps_savePrefix;
    std::string outObsDataFile = sureyPtr->obsData_Filename_;
    std::vector<double> freqs = sourcePtr->getFrequencies();
    if (sourceType == SourceType::AEM_LOOP || sourceType == SourceType::AEM_Dipole) {
        vfemInfo.log(spdlog::level::info, "设置  AEM 测点信息到物理求解器...");
        setAEMsurvey(physicsPtr, vfemInfo);
        vfemInfo.log(spdlog::level::info, "AEM同步 观测系统 到全部节点...");
        physicsPtr->octreeVFEM.gatherSimulationInfo();
        vfemInfo.log(spdlog::level::info, "AEM同步 模型信息 到全部节点...");
        physicsPtr->octreeVFEM.gatherModelInfo();
        physicsPtr->octreeVFEM.simulation_AEM(mpiComm, mumps_saveDir, mumps_savePrefix);
        physicsPtr->octreeVFEM.saveObsData(outObsDataFile);
    }else{
        std::shared_ptr<WFEMSource> wfemPtr = std::dynamic_pointer_cast<WFEMSource>(sourcePtr);
        std::string WFEM_Ep_OFilename_ = wfemPtr->getWFEM_Ep_OFilename();
        std::string WFEM_EP_IFilename_ = wfemPtr->getWFEM_Ep_IFilename();
        vfemInfo.log(spdlog::level::info, "设置 WFEM 测点信息到物理求解器...");
        setWFEMReceivers(physicsPtr,vfemInfo);
        vfemInfo.log(spdlog::level::info, "同步 模型信息 到全部节点...");
        physicsPtr->octreeVFEM.gatherModelInfo();
        if (getWFEMEP(physicsPtr, vfemInfo)) {
            vfemInfo.log(spdlog::level::info, "WFEM棱边信息读取成功, 开始正演(simulation_WFEM)...");
            vfemInfo.log(spdlog::level::info, "mumps缓存目录:{},前缀{}",mumps_saveDir,mumps_savePrefix);
            physicsPtr->octreeVFEM.simulation_WFEM(mpiComm, mumps_saveDir, mumps_savePrefix);

            vfemInfo.log(spdlog::level::info, "写入仿真数据到:{}...", outObsDataFile);
            physicsPtr->octreeVFEM.write_yPreds_WFEM(outObsDataFile);

            vfemInfo.log(spdlog::level::info, "(测试,无意义)读取仿真数据:{}...", outObsDataFile);
            physicsPtr->octreeVFEM.read_yObs_WFEM(physicsPtr->octreeVFEM.yObs, outObsDataFile);
            vfemInfo.log(spdlog::level::info, "(测试,无意义)仿真数据读取成功.退出...");
        }
    }
}

void hostInversion(VFEMinfo& vfemInfo, std::shared_ptr<PhysicsFDEM<double>>& physicsPtr, const int rank, const int& size, const int& root, MPI_Comm& mpiComm){
    vfemInfo.log(spdlog::level::info, "========================================");
    vfemInfo.log(spdlog::level::info, "=========!!!   Inversion   !!!==========");
    vfemInfo.log(spdlog::level::info, "========================================");
    /*获取一些基本的信息*/
    std::shared_ptr<Survey> sureyPtr = vfemInfo.survey_;
    std::shared_ptr<Grid> gridPtr = vfemInfo.grid_;
    std::shared_ptr<Source> sourcePtr = sureyPtr->sourcePtr_->clonePtr();
    OctreeVFEMmpi& octree = physicsPtr->octreeVFEM;
    SourceType sourceType = sourcePtr->getType();
    std::string mumps_saveDir = vfemInfo.mumps_saveDir;
    std::string mumps_savePrefix = vfemInfo.mumps_savePrefix;
    std::string loadObsDataFile = sureyPtr->obsData_Filename_;
    std::vector<double> freqs = sourcePtr->getFrequencies();

    /*设置正则化算法*/
    auto smoothRegPtr = std::make_shared<RegularizationFDEM<double>>();
    smoothRegPtr->set_logger(vfemInfo.getLogger());

    /*设置 反演算法*/
    // GeophysicsInversion::LBFGS<double> geo_inversion(physicsPtr, smoothRegPtr);
    // geo_inversion.memorySize = 20;
    GeophysicsInversion::GaussNewtonInverter<double> geo_inversion(physicsPtr, smoothRegPtr);
    geo_inversion.set_logger(vfemInfo.getLogger());

    //读取数据
    vfemInfo.log(spdlog::level::info, "读取反演数据:{}...", sureyPtr->obsData_Filename_);
    /*CSEM 获取正反演的一次场*/
    if (sourceType != SourceType::AEM_LOOP && sourceType != SourceType::AEM_Dipole) { //CSEM
        physicsPtr->octreeVFEM.read_yObs_WFEM(physicsPtr->octreeVFEM.yObs, sureyPtr->obsData_Filename_);//读取一些信息
        vfemInfo.log(spdlog::level::info, "读取观测数据成功..");
        if (!getWFEMEP(physicsPtr, vfemInfo)) return;
    }else{//AEM
        physicsPtr->octreeVFEM.readObsData(sureyPtr->obsData_Filename_);
        vfemInfo.log(spdlog::level::info, "读取观测数据成功..");
        double AirEC=1e-6;
        if (sourceType == SourceType::AEM_LOOP) AirEC = std::dynamic_pointer_cast<AEMLoop>(sourcePtr)->getAirEC();
        if (sourceType == SourceType::AEM_Dipole) AirEC = std::dynamic_pointer_cast<AEMDipole>(sourcePtr)->getAirEC();
        vfemInfo.log(spdlog::level::info, "(AEM)AirEC:{:.2e}, IE积分区域:[{}~{},{}~{}, {}~{}]", AirEC, sureyPtr->AEM_IEArea[0], sureyPtr->AEM_IEArea[1], sureyPtr->AEM_IEArea[2], sureyPtr->AEM_IEArea[3], sureyPtr->AEM_IEArea[4], sureyPtr->AEM_IEArea[5]);
        physicsPtr->octreeVFEM.setIntegralRangeForMultiPoint(sureyPtr->AEM_IEArea[0], sureyPtr->AEM_IEArea[1], sureyPtr->AEM_IEArea[2], sureyPtr->AEM_IEArea[3], sureyPtr->AEM_IEArea[4], sureyPtr->AEM_IEArea[5]);
        physicsPtr->octreeVFEM.setBackgroundEC_Green(AirEC);
        physicsPtr->octreeVFEM.gatherSimulationInfo();
    }
    
    /*设置反演的输出vtk*/
    std::string invVtkFile = gridPtr->grid_Filename_.substr(0, gridPtr->grid_Filename_.find_last_of('.')) + "_inv.vtk";
    strcpy(physicsPtr->octreeVFEM.invVtkFile, invVtkFile.c_str());
    vfemInfo.log(spdlog::level::info, "反演结果输出到:{}...", invVtkFile);

    /*开始反演*/
    //设置电导率变化范围（）必须首先，初始模型和参考模型会根据这两个值改变
    physicsPtr->octreeVFEM.setECrange(sureyPtr->invECmax, sureyPtr->invECmin);

    
    Eigen::MatrixXcd XRef, XInit;
    Eigen::VectorXcd XReal, XOut;
    Eigen::VectorXd logXinit, logXref;
    XRef  = sureyPtr->invInitEC*Eigen::MatrixXcd::Ones(physicsPtr->octreeVFEM.modelSize, 1); //设置参考模型,
    XInit = 1.001*sureyPtr->invInitEC*Eigen::MatrixXcd::Ones(physicsPtr->octreeVFEM.modelSize, 1); //设置初始模型
    
    //设置参考模型 给物理场模块(似乎已经没用了)
    physicsPtr->octreeVFEM.setRefModel(XRef);
    physicsPtr->octreeVFEM.setInvInitModel(XInit);

    /*设置重建数据*/
    physicsPtr->octreeVFEM.setObsDataFilename(sureyPtr->recData_Filename_);

    /*设置反演参数*/
    logXinit = physicsPtr->octreeVFEM.EC2lnEC(XInit).real(); //这是反演中使用的模型
    logXref = physicsPtr->octreeVFEM.EC2lnEC(XRef).real(); //这是反演中使用的模型
    double configModSize = physicsPtr->octreeVFEM.modelSize;// 辅助变量
    double configDataSize = physicsPtr->octreeVFEM.yObs.size();// 辅助变量
    GeophysicsInversion::InversionConfig<double> config;
    auto configPtr = std::make_shared<GeophysicsInversion::InversionConfig<double>>();
    configPtr->observations.resize(configDataSize*2);
    configPtr->observations.segment(0, configDataSize) = physicsPtr->octreeVFEM.yObs.real();
    configPtr->observations.segment(configDataSize, configDataSize) = physicsPtr->octreeVFEM.yObs.imag();
    configPtr->initialModel.resize(configModSize);
    configPtr->initialModel = logXinit;
        /*wait modified 还没有加噪声，就设置的0.01的方差*/
    double Wy_invertRatio = 1.0/sureyPtr->WyRatio;
    vfemInfo.log(spdlog::level::info, "数据约束项倒数: Wy_invertRatio:{}...", Wy_invertRatio);
    configPtr->observationWeights = (Wy_invertRatio/configPtr->observations.array()).matrix().asDiagonal();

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
    // 初始化 MPI
    int rank, size;
    MPI_Comm mpiComm = MPI_COMM_WORLD;
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(mpiComm, &rank);
    MPI_Comm_size(mpiComm, &size);
    int root = 0;
    std::string loadJson = "Default___";
    /*解析输入参数是正演还是反演*/
    bool argv_runINV =false;//是否进行反演
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--inv" || std::string(argv[i]) == "--INV" 
        || std::string(argv[i]) == "-inv" || std::string(argv[i]) == "-INV") {
            argv_runINV = true;}
        if (std::string(argv[i]) == "-json" || std::string(argv[i]) == "-Json"){
            loadJson = std::string(argv[i+1]);
        }
    }

    char chPtr[1024];
    if(rank==0){
        if(loadJson=="Default___") loadJson = genDefaultVFEMinfo("./workspace/AEMFreq4");
        strcpy(chPtr, loadJson.c_str());
        MPI_Bcast(chPtr, 1024, MPI_CHAR, 0, mpiComm);//广播路径
    }else{
        MPI_Bcast(chPtr, 1024, MPI_CHAR, 0, mpiComm);//广播路径
        loadJson = std::string(chPtr);
    }
    nlohmann::json j;
    std::ifstream i(loadJson);
    i >> j;
    i.close();
    VFEMinfo vfemInfo = j;
    vfemInfo.initLogger();
    auto logger = vfemInfo.getLogger();

    std::shared_ptr<Grid> gridPtr = vfemInfo.grid_;
    std::shared_ptr<Survey> sureyPtr = vfemInfo.survey_;
    std::shared_ptr<Source> sourcePtr = sureyPtr->sourcePtr_->clonePtr();

    SourceType sourceType = sourcePtr->getType();
    int worktype=1;// 0：AEM，1：WFEM
    if (sourceType == SourceType::AEM_LOOP || sourceType == SourceType::AEM_Dipole) worktype = 0;
    if(rank==root) logger->log(spdlog::level::info, "源工作方式：{}, 工作模式：{}", Source::getTypeName(sourceType), worktype==0?"AEM":"WFEM");

    /*grid*/
    double halfXYZ = 3.0*std::pow(2,10);
    vec3 halfSize(gridPtr->grid_halfSize_(0), gridPtr->grid_halfSize_(1), gridPtr->grid_halfSize_(2));
    vec3 center(gridPtr->grid_origin_(0), gridPtr->grid_origin_(1), gridPtr->grid_origin_(2));
    auto physicsPtr = std::make_shared<PhysicsFDEM<double>>(center, 1e-6, halfSize, gridPtr->grid_maxDepth_, gridPtr->grid_minDepth_);
    physicsPtr->set_logger(vfemInfo.getLogger());
    physicsPtr->octreeVFEM.logger = logger;
    physicsPtr->setWorkType(worktype);//设置工作模式，0：AEM，1：WFEM
    physicsPtr->setMPIComm(mpiComm);
    
    /*定义反演区域*/
    double mayMods[6]={sureyPtr->inv_modRegion_[0], sureyPtr->inv_modRegion_[1], 
                        sureyPtr->inv_modRegion_[2], sureyPtr->inv_modRegion_[3], 
                        sureyPtr->inv_modRegion_[4], sureyPtr->inv_modRegion_[5]};
    auto isCellModel = [&mayMods](double x, double y, double z) -> bool {
        if(x>mayMods[0] && x<mayMods[1] && y>mayMods[2] && y<mayMods[3] && z>mayMods[4] && z<mayMods[5]) return true;
        return false;
    };
    if(rank==root)logger->log(spdlog::level::info, "模型区域：[{}, {}]x[{}, {}]x[{}, {}]", mayMods[0], mayMods[1], mayMods[2], mayMods[3], mayMods[4], mayMods[5]);

    /*生成网格*/
    if(rank==root)logger->log(spdlog::level::info, "生成网格...");
    genGrid(gridPtr, sureyPtr, physicsPtr, argv_runINV, rank, size, root);
    if (rank == root) { // output octree
        physicsPtr->octreeVFEM.toVTKFile(gridPtr->grid_Filename_.c_str());
        logger->log(spdlog::level::info, "outGrid is:{}", gridPtr->grid_Filename_);
    }//endif

    /*从网格信息中获取MUMPS的一些信息*/
    int cells = physicsPtr->octreeVFEM.totalLeafCellPtr.size(), edges = physicsPtr->octreeVFEM.totalIndexEdgeNum;
    std::string baseInfo = "MUMPS_cell_"+std::to_string(cells)+"_edge_"+std::to_string(edges);
    std::filesystem::path mumpsPath(vfemInfo.mumps_saveDir);
    std::string mumps_saveDir = (mumpsPath/baseInfo).string();
    std::string mumps_prefix = vfemInfo.mumps_savePrefix;
    physicsPtr->setMUMPSPath(mumps_saveDir, mumps_prefix);

    /*设置模型参数矢量*/
    physicsPtr->octreeVFEM.updateMaterialsFromCells(isCellModel);//设置模型参数矢量
    if (rank==root) logger->log(spdlog::level::info, "从网格中更新模型参数到矢量..., size:{}", physicsPtr->octreeVFEM.modelSize);

    /*开始工作*/
    if (rank!=root) localWork(vfemInfo, physicsPtr, rank, size, root, mpiComm);
    else if (!argv_runINV){
        hostSimulation(vfemInfo, physicsPtr, rank, size, root, mpiComm);
    }else{
        hostInversion(vfemInfo, physicsPtr, rank, size, root, mpiComm);
    }

    int task=-1;
    if (rank==root) MPI_Bcast(&task, 1, MPI_INT, root, mpiComm);
    if (rank==1) vfemInfo.log(spdlog::level::info, "rank[{}], finished!", rank);
    MPI_Finalize();
    return 0;
}