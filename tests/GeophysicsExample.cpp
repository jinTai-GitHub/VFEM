#include <iostream>
#include <fstream>
#include <cassert>
#include <cmath>
#include "../src/Octree.cpp"
#include "../src/OctreeVFEMmpi.cpp"
#include "test_inversion.hpp"
#include "spdlog/spdlog.h"//日志库
#include "spdlog/sinks/basic_file_sink.h"//文件日志
#include "spdlog/sinks/stdout_color_sinks.h"//color need 应该是指多进程多线程之类的

/*罗德里格斯旋转公式(Rodrigues' Rotation Formula)*/
/*绕轴逆时针旋转*/
void rodrigues_rotation(Eigen::Matrix3d &outMatrix, const Eigen::Vector3d &rotateAxisNorm, const double &rotateAngle){
    Eigen::Vector3d r = rotateAxisNorm.normalized();
    double rx = r(0); 
    double ry = r(1);
    double rz = r(2);
    Eigen::Matrix3d Mmat = Eigen::MatrixXd::Zero(3, 3);
    Mmat(0,1) = -1.0*rz;
    Mmat(0,2) = ry;
    Mmat(1,0) = rz;
    Mmat(1,2) = -1.0*rx;
    Mmat(2,0) = -1.0*ry;
    Mmat(2,1) = rx;
    Eigen::Matrix3d Imat = Eigen::MatrixXd::Identity(3, 3);
    outMatrix = std::cos(rotateAngle)*Imat+ (1.0-std::cos(rotateAngle))*r*r.transpose()+std::sin(rotateAngle)*Mmat;
}


void makeOctree_example3d01(OctreeVFEMmpi &octree){
    Eigen::Vector3d cubeRedCenter, cubeYellowCenter, cubeHalfSize;
    cubeRedCenter << 0.0, -2.0, -5.0;
    cubeYellowCenter<< 0.0, 2.0, 5.0;
    cubeHalfSize << 1.0, 1.0, 1.0;
    Eigen::VectorXd rangeCubeRed(6), rangeCubeYellow(6), rangeSource(6), modelSpace(6);
    rangeCubeRed << cubeRedCenter[0]-cubeHalfSize[0], cubeRedCenter[0]+cubeHalfSize[0], 
                    cubeRedCenter[1]-cubeHalfSize[1], cubeRedCenter[1]+cubeHalfSize[1], 
                    cubeRedCenter[2]-cubeHalfSize[2], cubeRedCenter[2]+cubeHalfSize[2];
    rangeCubeYellow << cubeYellowCenter[0]-cubeHalfSize[0], cubeYellowCenter[0]+cubeHalfSize[0],
                    cubeYellowCenter[1]-cubeHalfSize[1], cubeYellowCenter[1]+cubeHalfSize[1],
                    cubeYellowCenter[2]-cubeHalfSize[2], cubeYellowCenter[2]+cubeHalfSize[2];
    rangeSource<< -5.0, 5.0, -5.0, 5.0, -18.0, 18.0;
    modelSpace<< -10.0, 10.0, -10.0, 10.0, -25.0, 25.0;
    auto cubeRedFunc = [&rangeCubeRed](double x,double y,double z)->double{
        if(x>rangeCubeRed[0] && x<rangeCubeRed[1] && y>rangeCubeRed[2] && y<rangeCubeRed[3] && z>rangeCubeRed[4] && z<rangeCubeRed[5]
        ) return -1.0;
        return 1.0;
    };
    auto cubeYellowFunc = [&rangeCubeYellow](double x,double y,double z)->double{
        if(x>rangeCubeYellow[0] && x<rangeCubeYellow[1] && y>rangeCubeYellow[2] && y<rangeCubeYellow[3] && z>rangeCubeYellow[4] && z<rangeCubeYellow[5]
        ) return -1.0;
        return 1.0;
    };
    auto funSource = [&rangeSource](double x,double y,double z)->double{
        if (
            x>rangeSource[0] && x<rangeSource[1] && y>rangeSource[2] && y<rangeSource[3] && z>rangeSource[4] && z<rangeSource[5]
        ) return -1.0;
        return 1.0;
    };
    auto funModel = [&modelSpace](double x,double y,double z)->double{
        if (
            x>modelSpace[0] && x<modelSpace[1] && y>modelSpace[2] && y<modelSpace[3] && z>modelSpace[4] && z<modelSpace[5]
        ) return -1.0;
        return 1.0;
    };
    octree.subdivideWithMetralFunc((uint64_t)14, (uint64_t)14, 1, rangeCubeRed.data(), 6, cubeRedFunc);
    octree.subdivideWithMetralFunc((uint64_t)14, (uint64_t)14, 0.33, rangeCubeYellow.data(), 6, cubeYellowFunc);
    octree.subdivideWithMetralFunc((uint64_t)13, (uint64_t)14, 0.1, rangeSource.data(), 6, funSource);
    // octree.subdivideWithMetralFunc((uint64_t)11, (uint64_t)14, 0.1, modelSpace.data(), 6, funModel);
    octree.subdivideByECcheck(1e-2, 14, 2);
    octree.subdivideBalanced();

    auto globalEC = [&rangeCubeRed, &rangeCubeYellow](double x,double y,double z)->double{
        if(x>rangeCubeRed[0] && x<rangeCubeRed[1] && y>rangeCubeRed[2] && y<rangeCubeRed[3] && z>rangeCubeRed[4] && z<rangeCubeRed[5]){
            return 1.0;
        }else if(x>rangeCubeYellow[0] && x<rangeCubeYellow[1] && y>rangeCubeYellow[2] && y<rangeCubeYellow[3] && z>rangeCubeYellow[4] && z<rangeCubeYellow[5]){
            return 0.33;
        }else{
            return 0.1;
        }
    };
    octree.setMetrialWithFunc(globalEC); 
    octree.updateIndex();
};

void makeOctree_example3d02(OctreeVFEMmpi &octree){
    //这个模型用来生成柱坐标系的异常体
    //cubeCylinder
    Eigen::Vector3d cylinCubeRed, cylinCubeYellow, cylinCubeHalfSize;
    cylinCubeRed<< 5.0, -90.0/180.0*M_PI, -5.0;//rho, theta, z
    cylinCubeYellow<< 5.0, 90.0/180.0*M_PI, 5.0;//rho, theta, z
    cylinCubeHalfSize<< 0.5, 15.0/180.0*M_PI, 3.0;
    Eigen::VectorXd rangeCylinCubeRed(6), rangeCylinCubeYellow(6), outerRangeCylinRed(6), outerRangeCylinYellow(6);
    rangeCylinCubeRed << cylinCubeRed[0]-cylinCubeHalfSize[0], cylinCubeRed[0]+cylinCubeHalfSize[0],
                    cylinCubeRed[1]-cylinCubeHalfSize[1], cylinCubeRed[1]+cylinCubeHalfSize[1],
                    cylinCubeRed[2]-cylinCubeHalfSize[2], cylinCubeRed[2]+cylinCubeHalfSize[2];
    rangeCylinCubeYellow << cylinCubeYellow[0]-cylinCubeHalfSize[0], cylinCubeYellow[0]+cylinCubeHalfSize[0],
                    cylinCubeYellow[1]-cylinCubeHalfSize[1], cylinCubeYellow[1]+cylinCubeHalfSize[1],
                    cylinCubeYellow[2]-cylinCubeHalfSize[2], cylinCubeYellow[2]+cylinCubeHalfSize[2];
    outerRangeCylinRed << -2,2, -6,-3.5, -8,-2;
    outerRangeCylinYellow << -2,2, 3.5, 6, 2, 8;
    auto cylinCubeRedFunc = [&rangeCylinCubeRed](double x, double y, double z)->double{
        Eigen::Vector3d cylinLoc;
        cylinLoc[0] = sqrt(x*x+y*y);
        cylinLoc[1] = atan2(y,x);
        cylinLoc[2] = z;
        if(cylinLoc[0]>rangeCylinCubeRed[0] && cylinLoc[0]<rangeCylinCubeRed[1] && cylinLoc[1]>rangeCylinCubeRed[2] && cylinLoc[1]<rangeCylinCubeRed[3] && cylinLoc[2]>rangeCylinCubeRed[4] && cylinLoc[2]<rangeCylinCubeRed[5]){
            return -1.0;
        }else{
            return 1.0;
        }
    };
    auto cylinCubeYellowFunc = [&rangeCylinCubeYellow](double x, double y, double z)->double{
        Eigen::Vector3d cylinLoc;
        cylinLoc[0] = sqrt(x*x+y*y);
        cylinLoc[1] = atan2(y,x);
        cylinLoc[2] = z;
        if(cylinLoc[0]>rangeCylinCubeYellow[0] && cylinLoc[0]<rangeCylinCubeYellow[1] && cylinLoc[1]>rangeCylinCubeYellow[2] && cylinLoc[1]<rangeCylinCubeYellow[3] && cylinLoc[2]>rangeCylinCubeYellow[4] && cylinLoc[2]<rangeCylinCubeYellow[5]){
            return -1.0;
        }else{
            return 1.0;
        }
    };

    //source and modelsapce
    Eigen::VectorXd rangeSource(6), modelSpace(6);
    rangeSource<< -1.0, 1.0, -1.0, 1.0, -22.0, 22.0;
    modelSpace<< -10.0, 10.0, -10.0, 10.0, -25.0, 25.0;
    auto funSource = [&rangeSource](double x,double y,double z)->double{
        if (
            x>rangeSource[0] && x<rangeSource[1] && y>rangeSource[2] && y<rangeSource[3] && z>rangeSource[4] && z<rangeSource[5]
        ) return -1.0;
        return 1.0;
    };
    auto funModel = [&modelSpace](double x,double y,double z)->double{
        if (
            x>modelSpace[0] && x<modelSpace[1] && y>modelSpace[2] && y<modelSpace[3] && z>modelSpace[4] && z<modelSpace[5]
        ) return -1.0;
        return 1.0;
    };

    //cube XYX model
    Eigen::Vector3d cubeRedCenter, cubeYellowCenter, cubeHalfSize;
    cubeRedCenter << 0.0, -5.0, -5.0;
    cubeYellowCenter<< 0.0, 5.0, 5.0;
    cubeHalfSize << 3.0, 0.25, 3.0;
    Eigen::VectorXd rangeCubeRed(6), rangeCubeYellow(6);
    rangeCubeRed << cubeRedCenter[0]-cubeHalfSize[0], cubeRedCenter[0]+cubeHalfSize[0], 
                    cubeRedCenter[1]-cubeHalfSize[1], cubeRedCenter[1]+cubeHalfSize[1], 
                    cubeRedCenter[2]-cubeHalfSize[2], cubeRedCenter[2]+cubeHalfSize[2];
    rangeCubeYellow << cubeYellowCenter[0]-cubeHalfSize[0], cubeYellowCenter[0]+cubeHalfSize[0],
                    cubeYellowCenter[1]-cubeHalfSize[1], cubeYellowCenter[1]+cubeHalfSize[1],
                    cubeYellowCenter[2]-cubeHalfSize[2], cubeYellowCenter[2]+cubeHalfSize[2];
    auto cubeRedFunc = [&rangeCubeRed](double x,double y,double z)->double{
        if(x>rangeCubeRed[0] && x<rangeCubeRed[1] && y>rangeCubeRed[2] && y<rangeCubeRed[3] && z>rangeCubeRed[4] && z<rangeCubeRed[5]
        ) return -1.0;
        return 1.0;
    };
    auto cubeYellowFunc = [&rangeCubeYellow](double x,double y,double z)->double{
        if(x>rangeCubeYellow[0] && x<rangeCubeYellow[1] && y>rangeCubeYellow[2] && y<rangeCubeYellow[3] && z>rangeCubeYellow[4] && z<rangeCubeYellow[5]
        ) return -1.0;
        return 1.0;
    };

    // octree.subdivideWithMetralFunc((uint64_t)14, (uint64_t)14, 1, rangeCubeRed.data(), 6, cubeRedFunc);
    // octree.subdivideWithMetralFunc((uint64_t)14, (uint64_t)14, 0.33, rangeCubeYellow.data(), 6, cubeYellowFunc);
    octree.subdivideWithMetralFunc((uint64_t)13, (uint64_t)14, 1, outerRangeCylinRed.data(), 6, cylinCubeRedFunc);
    octree.subdivideWithMetralFunc((uint64_t)13, (uint64_t)14, 0.33, outerRangeCylinYellow.data(), 6, cylinCubeYellowFunc);
    octree.subdivideWithMetralFunc((uint64_t)13, (uint64_t)14, 0.1, rangeSource.data(), 6, funSource);
    // octree.subdivideWithMetralFunc((uint64_t)11, (uint64_t)14, 0.1, modelSpace.data(), 6, funModel);
    octree.subdivideByECcheck(1e-2, 14, 2);
    octree.subdivideBalanced();

    auto globalEC = [&rangeCubeRed, &rangeCubeYellow, &rangeCylinCubeRed, &rangeCylinCubeYellow](double x,double y,double z)->double{
        Eigen::Vector3d cylinLoc;
        cylinLoc[0] = sqrt(x*x+y*y);
        cylinLoc[1] = atan2(y,x);
        cylinLoc[2] = z;
        //cylinder cube
        if(cylinLoc[0]>rangeCylinCubeRed[0] && cylinLoc[0]<rangeCylinCubeRed[1] && cylinLoc[1]>rangeCylinCubeRed[2] && cylinLoc[1]<rangeCylinCubeRed[3] && cylinLoc[2]>rangeCylinCubeRed[4] && cylinLoc[2]<rangeCylinCubeRed[5]){
            return 0.1;
        }else if(cylinLoc[0]>rangeCylinCubeYellow[0] && cylinLoc[0]<rangeCylinCubeYellow[1] && cylinLoc[1]>rangeCylinCubeYellow[2] && cylinLoc[1]<rangeCylinCubeYellow[3] && cylinLoc[2]>rangeCylinCubeYellow[4] && cylinLoc[2]<rangeCylinCubeYellow[5]){
            return 0.033;
        }else{
            return 0.01;
        }
        // if(x>rangeCubeRed[0] && x<rangeCubeRed[1] && y>rangeCubeRed[2] && y<rangeCubeRed[3] && z>rangeCubeRed[4] && z<rangeCubeRed[5]){
        //     return 1.0;
        // }else if(x>rangeCubeYellow[0] && x<rangeCubeYellow[1] && y>rangeCubeYellow[2] && y<rangeCubeYellow[3] && z>rangeCubeYellow[4] && z<rangeCubeYellow[5]){
        //     return 0.33;
        // }else{
        //     return 0.1;
        // }
    };
    octree.setMetrialWithFunc(globalEC); 
    octree.updateIndex();
};

void setTotalSource_example3d01(OctreeVFEMmpi &octree, uint64_t EMItype=0){
    static std::shared_ptr<spdlog::logger> logger = spdlog::get(GLOBAL_LOGGER_JINTAI);
    //设置计算时的一次场采用的介质电导率
    octree.setBackgroundEC(0.1);
    //设置积分foorprint size
    octree.setIntegralRangeForMultiPoint(-10, 10, -10, 10, -10, 10); //x_min, x_max, y_min, y_max, z_min, z_max
    //设置每个源位置的源强度和频率
    uint64_t nFreqs = 1;
    double moment = 1.0, frequency = 9000.0;
    Eigen::VectorXd multi_momentForEachSource = Eigen::VectorXd::Constant(nFreqs, moment);
    Eigen::VectorXd multi_freqsForEachSource = Eigen::VectorXd::Constant(nFreqs, frequency);
    octree.setInfoForEachSource(Eigen::Map<Eigen::MatrixXd> (multi_momentForEachSource.data(), 1, nFreqs),
                            Eigen::Map<Eigen::MatrixXd> (multi_freqsForEachSource.data(), 1, nFreqs));
    //设置源位置
    uint64_t nPhi = 60;
    // uint64_t nPhi = 8;
    logger->trace("nPhi may modified 可能被调整了:{},", nPhi);
    double zStart = -15.0, zEnd=15.0;
    // double zLenCell = (zEnd-zStart)/nZ;
    double zLenCell =0.2;
    uint64_t nZ = std::ceil((zEnd-zStart)/zLenCell);
    uint64_t nPt = nPhi*nZ;
    double phiStart = -180.0, phiEnd=180.0;
    logger->trace("nFreqs:{}, nPhi:{}, nZ:{}, nPt:{}, zStart:{}, zEnd:{}, zLenCell:{}", nFreqs, nPhi, nZ, nPt, zStart, zEnd, zLenCell);
    uint64_t EMIconfigureNumber = 4; //HCP1.0, PERPx1.1, HCP2.0, PERPx2.1
    assert(EMItype <EMIconfigureNumber && EMItype >=0);
    Eigen::MatrixXd EMIhalfShift(3, EMIconfigureNumber);   //相对于测点的偏移
    EMIhalfShift.setZero();
    EMIhalfShift.row(0)<< 1.0/2.0, 1.1/2.0, 2.0/2.0, 2.1/2.0;
    Eigen::MatrixXd EMIDir_xyz(3, EMIconfigureNumber+1);   //初始方向+源方向
    EMIDir_xyz.setZero(); //
    EMIDir_xyz.col(0) << 0,0,1; //source HCP 
    EMIDir_xyz.col(1) << 0,0,1; //HCP1.0
    EMIDir_xyz.col(2) << 1,0,0; //PERPx1.1
    EMIDir_xyz.col(3) << 0,0,1; //HCP2.0
    EMIDir_xyz.col(4) << 1,0,0; //PERPx2.1

    auto circShiftMatrix = [](Eigen::MatrixXd &Matrix, int64_t shiftLen)->void{
        while (shiftLen < 0) {shiftLen+=Matrix.cols();}
        Matrix.setZero(Matrix.rows(), Matrix.cols()); //赋值为0
        for(size_t idx =0; idx< (size_t)Matrix.rows(); ++idx){
            Matrix(idx, (idx+shiftLen)%(Matrix.cols()) )=1.0;
        }
    };
    auto xyzToAngle = [](Eigen::Vector3d &xyz)->void{
        double theta = std::atan2(xyz(2), std::sqrt(xyz(0)*xyz(0)+xyz(1)*xyz(1)));
        double phi = std::atan2(xyz(1), xyz(0));
        xyz(0) = phi*180.0/M_PI;
        xyz(1) = theta*180.0/M_PI;
    };

    Eigen::MatrixXd trans_xyz2zxy(3, 3);
    int64_t shiftLen = 1;
    circShiftMatrix(trans_xyz2zxy, shiftLen); 
    EMIhalfShift = trans_xyz2zxy*EMIhalfShift; //仪器旋转到指向z轴
    logger->trace("EMIhalfShift: {:2f},{:2f},{:2f}", EMIhalfShift(0), EMIhalfShift(1), EMIhalfShift(2));

    Eigen::MatrixXd multiSource_Loc(3, nPt);
    Eigen::MatrixXd multiSource_Dir(3, nPt);
    Eigen::MatrixXd multiTarget_Loc(3, nPt);
    Eigen::MatrixXd multiTarget_Dir(3, nPt);
    Eigen::MatrixXi multiSource_IsMagDipole(1, nPt);

    Eigen::Vector3d loc; 
    loc.setZero();
    double phi_source, phi_target, theta_source, theta_target;
    Eigen::Matrix3d rotMat;
    Eigen::Vector3d rotAxis;
    rotAxis<<1,0,0;
    for(uint64_t iZ = 0; iZ<nZ; iZ++){
        for(uint64_t iPhi = 0; iPhi<nPhi; iPhi++){
            uint64_t idPt = iZ*nPhi+iPhi;
            double rotAngle = iPhi*360.0/nPhi;// 角度制
            // rotAngle=90.0;
            loc<< 0.0, 0.0, zStart+iZ*zLenCell+0.5*zLenCell;
            multiSource_Loc.col(idPt) = loc - EMIhalfShift.col(EMItype);
            multiTarget_Loc.col(idPt) = loc + EMIhalfShift.col(EMItype);
            rodrigues_rotation(rotMat, rotAxis, rotAngle/180.0*M_PI);
            multiSource_Dir.col(idPt) = trans_xyz2zxy*rotMat*EMIDir_xyz.col(0);
            multiTarget_Dir.col(idPt) = trans_xyz2zxy*rotMat*EMIDir_xyz.col(EMItype+1);
            multiSource_IsMagDipole(idPt) = (int)true;
            Eigen::Vector3d source_Dir, target_Dir;
            source_Dir = multiSource_Dir.col(idPt);
            target_Dir = multiTarget_Dir.col(idPt);
            xyzToAngle(source_Dir);
            xyzToAngle(target_Dir);
            if(iZ==0){
                logger->trace("rotAngle: {},sDep:{},RDep:{} T: phi:{:2f},theta:{:2f}, S: phi:{:2f},theta:{:2f}", 
                rotAngle,
                multiSource_Loc(2, idPt), multiTarget_Loc(2, idPt),
                source_Dir(0), source_Dir(1),
                target_Dir(0), target_Dir(1));
            }//endif
        }
    }
    logger->trace("total pt: {}", nPt);
    octree.setMultiPointInfo(Eigen::Map<Eigen::MatrixXd> (multiSource_Loc.data(), 3, nPt),
                        Eigen::Map<Eigen::MatrixXd> (multiSource_Dir.data(), 3, nPt),
                        Eigen::Map<Eigen::MatrixXd> (multiTarget_Loc.data(), 3, nPt),
                        Eigen::Map<Eigen::MatrixXd> (multiTarget_Dir.data(), 3, nPt),
                        Eigen::Map<Eigen::MatrixXi> (multiSource_IsMagDipole.data(), 1, nPt));
    
}

void setOneSource(OctreeVFEMmpi &octree, uint64_t EMItype=0){
    static std::shared_ptr<spdlog::logger> logger = spdlog::get(GLOBAL_LOGGER_JINTAI);
    //设置计算时的一次场采用的介质电导率
    octree.setBackgroundEC(0.1);
    //设置积分foorprint size
    octree.setIntegralRangeForMultiPoint(-10, 10, -10, 10, -10, 10); //x_min, x_max, y_min, y_max, z_min, z_max
    //设置每个源位置的源强度和频率
    uint64_t nFreqs = 1;
    double moment = 1.0, frequency = 9000.0;
    Eigen::VectorXd multi_momentForEachSource = Eigen::VectorXd::Constant(nFreqs, moment);
    Eigen::VectorXd multi_freqsForEachSource = Eigen::VectorXd::Constant(nFreqs, frequency);
    octree.setInfoForEachSource(Eigen::Map<Eigen::MatrixXd> (multi_momentForEachSource.data(), 1, nFreqs),
                            Eigen::Map<Eigen::MatrixXd> (multi_freqsForEachSource.data(), 1, nFreqs));
    //设置源位置
    uint64_t nPhi = 60;
    // uint64_t nPhi = 8;
    logger->trace("nPhi may modified 可能被调整了:{},", nPhi);
    double zStart = -15.0, zEnd=15.0;
    // double zLenCell = (zEnd-zStart)/nZ;
    double zLenCell =0.2;
    uint64_t nZ = std::ceil((zEnd-zStart)/zLenCell);
    uint64_t nPt = nPhi*nZ;
    uint64_t nPtChoosed = 1;
    double phiStart = -180.0, phiEnd=180.0;
    uint64_t EMIconfigureNumber = 4; //HCP1.0, PERPx1.1, HCP2.0, PERPx2.1
    assert(EMItype <EMIconfigureNumber && EMItype >=0);
    Eigen::MatrixXd EMIhalfShift(3, EMIconfigureNumber);   //相对于测点的偏移
    EMIhalfShift.setZero();
    EMIhalfShift.row(0)<< 1.0/2.0, 1.1/2.0, 2.0/2.0, 2.1/2.0;
    Eigen::MatrixXd EMIDir_xyz(3, EMIconfigureNumber+1);   //初始方向+源方向
    EMIDir_xyz.setZero(); //
    EMIDir_xyz.col(0) << 0,0,1; //source HCP 
    EMIDir_xyz.col(1) << 0,0,1; //HCP1.0
    EMIDir_xyz.col(2) << 1,0,0; //PERPx1.1
    EMIDir_xyz.col(3) << 0,0,1; //HCP2.0
    EMIDir_xyz.col(4) << 1,0,0; //PERPx2.1

    auto circShiftMatrix = [](Eigen::MatrixXd &Matrix, int64_t shiftLen)->void{
        while (shiftLen < 0) {shiftLen+=Matrix.cols();}
        Matrix.setZero(Matrix.rows(), Matrix.cols()); //赋值为0
        for(size_t idx =0; idx< (size_t)Matrix.rows(); ++idx){
            Matrix(idx, (idx+shiftLen)%(Matrix.cols()) )=1.0;
        }
    };
    auto xyzToAngle = [](Eigen::Vector3d &xyz)->void{
        double theta = std::atan2(xyz(2), std::sqrt(xyz(0)*xyz(0)+xyz(1)*xyz(1)));
        double phi = std::atan2(xyz(1), xyz(0));
        xyz(0) = phi*180.0/M_PI;
        xyz(1) = theta*180.0/M_PI;
    };

    Eigen::MatrixXd trans_xyz2zxy(3, 3);
    int64_t shiftLen = 1;
    circShiftMatrix(trans_xyz2zxy, shiftLen); 
    EMIhalfShift = trans_xyz2zxy*EMIhalfShift; //仪器旋转到指向z轴
    logger->trace("EMIhalfShift: {:2f},{:2f},{:2f}", EMIhalfShift(0), EMIhalfShift(1), EMIhalfShift(2));

    Eigen::MatrixXd multiSource_Loc(3, nPtChoosed);
    Eigen::MatrixXd multiSource_Dir(3, nPtChoosed);
    Eigen::MatrixXd multiTarget_Loc(3, nPtChoosed);
    Eigen::MatrixXd multiTarget_Dir(3, nPtChoosed);
    Eigen::MatrixXi multiSource_IsMagDipole(1, nPtChoosed);

    Eigen::Vector3d loc; 
    loc.setZero();
    double phi_source, phi_target, theta_source, theta_target;
    Eigen::Matrix3d rotMat;
    Eigen::Vector3d rotAxis;
    rotAxis<<1,0,0;
    uint64_t idChoosed;
    uint64_t idPt=0;
    multiSource_Loc.col(idPt) << 0,0,0;
    multiTarget_Loc.col(idPt) = multiSource_Loc.col(0) + 2*EMIhalfShift.col(EMItype);
    logger->trace("multiSource_Loc: {:2f},{:2f},{:2f}", multiSource_Loc(0), multiSource_Loc(1), multiSource_Loc(2));
    logger->trace("multiTarget_Loc: {:2f},{:2f},{:2f}", multiTarget_Loc(0), multiTarget_Loc(1), multiTarget_Loc(2));
    double rotAngle = 0.0;// 角度制
    rodrigues_rotation(rotMat, rotAxis, rotAngle/180.0*M_PI);
    multiSource_Dir.col(idPt) = trans_xyz2zxy*rotMat*EMIDir_xyz.col(0);
    multiTarget_Dir.col(idPt) = trans_xyz2zxy*rotMat*EMIDir_xyz.col(EMItype+1);
    multiSource_IsMagDipole(idPt) = (int)true;
    logger->trace("multiSource_IsMagDipole: {}", multiSource_IsMagDipole(idPt));
    logger->trace("multiSource_Dir: {:2f},{:2f},{:2f}", multiSource_Dir(0), multiSource_Dir(1), multiSource_Dir(2));
    logger->trace("multiTarget_Dir: {:2f},{:2f},{:2f}", multiTarget_Dir(0), multiTarget_Dir(1), multiTarget_Dir(2));
    octree.setMultiPointInfo(Eigen::Map<Eigen::MatrixXd> (multiSource_Loc.data(), 3, nPtChoosed),
                        Eigen::Map<Eigen::MatrixXd> (multiSource_Dir.data(), 3, nPtChoosed),
                        Eigen::Map<Eigen::MatrixXd> (multiTarget_Loc.data(), 3, nPtChoosed),
                        Eigen::Map<Eigen::MatrixXd> (multiTarget_Dir.data(), 3, nPtChoosed),
                        Eigen::Map<Eigen::MatrixXi> (multiSource_IsMagDipole.data(), 1, nPtChoosed));
}
void makeOctree_Figure4(OctreeVFEMmpi &octree){
    Eigen::Vector3d cubeRedCenter, cubeYellowCenter, cubeHalfSize;
    cubeRedCenter << 0.0, 0.0, 5.75;
    cubeHalfSize << 10.0, 10.0, 0.25;
    Eigen::VectorXd rangeCubeRed(6), rangeSource(6), modelSpace(6);
    rangeCubeRed << cubeRedCenter[0]-cubeHalfSize[0], cubeRedCenter[0]+cubeHalfSize[0], 
                    cubeRedCenter[1]-cubeHalfSize[1], cubeRedCenter[1]+cubeHalfSize[1], 
                    cubeRedCenter[2]-cubeHalfSize[2], cubeRedCenter[2]+cubeHalfSize[2];
    rangeSource<< -2.0, 2.0, -2.0, 2.0, -2.0, 2.0;
    auto cubeRedFunc = [&rangeCubeRed](double x,double y,double z)->double{
        if(x>rangeCubeRed[0] && x<rangeCubeRed[1] && y>rangeCubeRed[2] && y<rangeCubeRed[3] && z>rangeCubeRed[4] && z<rangeCubeRed[5]
        ) return -1.0;
        return 1.0;
    };
    auto funSource = [&rangeSource](double x,double y,double z)->double{
        if (
            x>rangeSource[0] && x<rangeSource[1] && y>rangeSource[2] && y<rangeSource[3] && z>rangeSource[4] && z<rangeSource[5]
        ) return -1.0;
        return 1.0;
    };
    octree.subdivideWithMetralFunc((uint64_t)12, (uint64_t)14, 1, rangeCubeRed.data(), 6, cubeRedFunc);
    octree.subdivideWithMetralFunc((uint64_t)12, (uint64_t)14, 0.1, rangeSource.data(), 6, funSource);
    octree.subdivideByECcheck(1e-2, 14, 2);
    octree.subdivideBalanced();

    auto globalEC = [&rangeCubeRed](double x,double y,double z)->double{
        if(x>rangeCubeRed[0] && x<rangeCubeRed[1] && y>rangeCubeRed[2] && y<rangeCubeRed[3] && z>rangeCubeRed[4] && z<rangeCubeRed[5]){
            return 0.1;
        }else{
            return 0.01;
        }
    };
    octree.setMetrialWithFunc(globalEC); 
    octree.updateIndex();
};

void setTotalSource_Figure4(OctreeVFEMmpi &octree, uint64_t EMItype=0){
    static std::shared_ptr<spdlog::logger> logger = spdlog::get(GLOBAL_LOGGER_JINTAI);

    uint64_t nPt = 1;
    uint64_t nFreqs=1;
    Eigen::MatrixXd multiSource_Loc(3, nPt);
    Eigen::MatrixXd multiSource_Dir(3, nPt);
    Eigen::MatrixXd multiTarget_Loc(3, nPt);
    Eigen::MatrixXd multiTarget_Dir(3, nPt);
    Eigen::MatrixXi multiSource_IsMagDipole(1, nPt);

    uint64_t EMIconfigureNumber = 4; //HCP1.0, PERPx1.1, HCP2.0, PERPx2.1
    assert(EMItype <EMIconfigureNumber && EMItype >=0);
    Eigen::MatrixXd EMIhalfShift(3, EMIconfigureNumber);   //相对于测点的偏移
    EMIhalfShift.setZero();
    EMIhalfShift.row(0)<< 1.0/2.0, 1.1/2.0, 2.0/2.0, 2.1/2.0;
    Eigen::MatrixXd EMIDir_xyz(3, EMIconfigureNumber+1);   //初始方向+源方向
    EMIDir_xyz.setZero();
    EMIDir_xyz.col(0)<<0,0,1; //source HCP
    EMIDir_xyz.col(1)<<0,0,1; //HCP1.0
    EMIDir_xyz.col(2)<<1,0,0; //PERPx1.1
    EMIDir_xyz.col(3)<<0,0,1; //HCP2.0
    EMIDir_xyz.col(4)<<1,0,0; //PERPx2.1
    Eigen::Vector3d loc; 
    for (uint64_t idPt=0; idPt<nPt; idPt++){
        loc<<0,0,0;
        loc<< 0.0, 0.0, -0.2;
        multiSource_Loc.col(idPt) = loc - EMIhalfShift.col(EMItype);
        multiTarget_Loc.col(idPt) = loc + EMIhalfShift.col(EMItype);
        multiSource_Dir.col(idPt) = EMIDir_xyz.col(EMItype);
        multiTarget_Dir.col(idPt) = EMIDir_xyz.col(EMItype+1);
        multiSource_IsMagDipole(idPt) = 1;
    }

    octree.setMultiPointInfo(Eigen::Map<Eigen::MatrixXd> (multiSource_Loc.data(), 3, nPt),
                        Eigen::Map<Eigen::MatrixXd> (multiSource_Dir.data(), 3, nPt),
                        Eigen::Map<Eigen::MatrixXd> (multiTarget_Loc.data(), 3, nPt),
                        Eigen::Map<Eigen::MatrixXd> (multiTarget_Dir.data(), 3, nPt),
                        Eigen::Map<Eigen::MatrixXi> (multiSource_IsMagDipole.data(), 1, nPt));
    
    double *multi_momentForEachSource = new double[nFreqs]{1.0};
    double *multi_freqsForEachSource = new double[nFreqs]{9000.0};
    octree.setInfoForEachSource(Eigen::Map<Eigen::MatrixXd> (multi_momentForEachSource, 1, nFreqs),
                            Eigen::Map<Eigen::MatrixXd> (multi_freqsForEachSource, 1, nFreqs));
    octree.setBackgroundEC(1e-2);
    octree.setIntegralRangeForMultiPoint(-50, 50, -50, 50, -50, 50); //x_min, x_max, y_min, y_max, z_min, z_max
    delete[] multi_momentForEachSource;
    delete[] multi_freqsForEachSource;
}

void test_Obj001_multiPtMPI_hostProcess_inversion(OctreeVFEMmpi &octree, bool isRUNinversion=true, uint64_t EMIconfigure=0) {
    bool IsSymmetric=true;
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    char *outGrid = "./outs/geophysicsExample001.vtk";
    octree.toVTKFile(outGrid);
    octree.logger->info("outGrid is:{}", outGrid);

    if(!isRUNinversion){//生成数据
        octree.logger->info("========================================");
        octree.logger->info("==========!!!   Forward   !!!===========");
        octree.logger->info("========================================");
        octree.logger->info("setTotalSource_obj001_inversion");//手动设置信息
        std::string saveFilename = "./outs/geophysicsExample001_config_" + std::to_string(EMIconfigure)+".csv";
        octree.logger->info("saveFilename is:{}", saveFilename);
        // setTotalSource_Figure4(octree, EMIconfigure);
        // setTotalSource_example3d01(octree, EMIconfigure);
        setOneSource(octree, EMIconfigure);
        octree.logger->info("gatherSimulationInfo");//测点信息同步到全部节点
        octree.gatherSimulationInfo();
        octree.logger->info("runPredictionParallel");
        bool evalAdjoint=false;
        octree.runPredictionParallel(IsSymmetric, evalAdjoint);
        //filename = "outs/geophysicsExample001.csv"+EMIconfigure;
        octree.saveObsData(saveFilename);

// #if true
        Eigen::VectorXd zArr(301);
        Eigen::VectorXd yArr(101);
        for(int i=0; i<yArr.size(); i++){
            yArr(i) = -5.0 + 0.1*i;
        }
        for(int i=0; i<zArr.size(); i++){   
            zArr(i) = -15.0 +0.05 + 0.1*i;
        }
        Eigen::MatrixXcd Exs(zArr.size(), yArr.size());
        Eigen::MatrixXcd Eys(zArr.size(), yArr.size());
        Eigen::MatrixXcd Ezs(zArr.size(), yArr.size());
        Eigen::MatrixXcd Exp(zArr.size(), yArr.size());
        Eigen::MatrixXcd Eyp(zArr.size(), yArr.size());
        Eigen::MatrixXcd Ezp(zArr.size(), yArr.size());
        Eigen::Vector3d evalLoc;
        Eigen::Vector3cd evalField;
        Eigen::Vector3d sourceDir;
        sourceDir<<0,0,1;
        Eigen::Vector3d relaLoc;
        for (int i=0; i<zArr.size(); i++){
            for (int j=0; j<yArr.size(); j++){
                evalLoc <<0.05, yArr(j), zArr(i);
                relaLoc <<0.05, yArr(j), zArr(i);
                octree.logger->info("evalLoc is:{}, {}, {}", evalLoc(0), evalLoc(1), evalLoc(2));
                octree.eval_Es_new(evalLoc.data(), 3, evalField.data(), 3);
                octree.logger->info("evalField is end for this pt.");
                Exs(i,j) = evalField(0);
                Eys(i,j) = evalField(1);
                Ezs(i,j) = evalField(2);
                octree.logger->info("eval_Ep ...");
                greenFuncField(Eigen::Map<Eigen::Vector3d>(sourceDir.data()),
                    Eigen::Map<Eigen::Vector3d> (relaLoc.data()),
                    Eigen::Map<Eigen::Vector3cd> (evalField.data()),
                    0.1, 9000, 1.0, false);
                octree.logger->info("eval_Ep is end for this pt.");
                Exp(i,j) = evalField(0);
                Eyp(i,j) = evalField(1);
                Ezp(i,j) = evalField(2);
            }
        }
        // save tofile
        std::string saveFieldFilename = "./outs/geophysicsExample001_field_" + std::to_string(EMIconfigure)+".csv";
        octree.logger->info("saveFieldFilename is:{}", saveFieldFilename);
        std::ofstream file(saveFieldFilename);
        file << "x,y,z,Exs.r,Exs.i,Eys.r,Eys.i,Ezs.r,Ezs.i,Exp.r,Exp.i,Eyp.r,Eyp.i,Ezp.r,Ezp.i" << std::endl;
        for (int i=0; i<zArr.size(); i++){
            for (int j=0; j<yArr.size(); j++){
            (
                file<<std::fixed << std::setprecision(2) << std::setw(6)
                << 0 << "," << yArr(j) << "," << zArr(i) << ","
                << std::scientific << std::setprecision(5) << std::setw(10)
                << Exs(i,j).real()<<","<< Exs(i,j).imag() << ","
                << Eys(i,j).real()<<","<< Eys(i,j).imag() << ","
                << Ezs(i,j).real()<<","<< Ezs(i,j).imag() << ","
                << Exp(i,j).real()<<","<< Exp(i,j).imag() << ","
                << Eyp(i,j).real()<<","<< Eyp(i,j).imag() << ","
                << Ezp(i,j).real()<<","<< Ezp(i,j).imag()
                << std::endl
            );
            }
        }
// #endif

    }else{
        octree.logger->info("========================================");
        octree.logger->info("==========!!!  Inversion  !!!===========");
        octree.logger->info("========================================");
        //读取数据（包括源位置频率）
        octree.logger->info("readObsData and sourceInfo...");
        octree.readObsData("./outs/geophysicsExample001.csv");
        double xyFootPrint=50.0;
        octree.setIntegralRangeForMultiPoint(-xyFootPrint, xyFootPrint, -xyFootPrint, xyFootPrint, -50, 50);//设置积分区间
        //测点信息同步到全部节点
        octree.gatherSimulationInfo();
        Eigen::MatrixXcd XRef(octree.modelSize, 1);
        XRef.setOnes();
        XRef *= 1e-2;//背景电导率
        octree.logger->info("setRefModel...");
        octree.setRefModel(XRef);//设置参考模型
        octree.logger->info("setInvInitModel...");
        octree.setInvInitModel(XRef);//设置初始模型
        octree.logger->info("setlambda...");
        octree.setlambda(1000.0, 1000.0, 1000.0, 1000.0);
        Eigen::VectorXcd XReal(octree.modelSize, 1), XOut(octree.modelSize, 1);
        octree.getModel(XReal);
        bool saveInvStep = true;
        char *vtkFile = "./outs/obj001_multi_InvRes.vtk";
        octree.logger->info("gaussNewtonInversion...");
        octree.gaussNewtonInversion(saveInvStep, vtkFile);
        octree.logger->info("getModel...");
        octree.getModel(XOut);
        
        octree.logger->info("outputmodel in {}...", "./outs/obj001_multi_InvRes.csv");
        std::ofstream file2("./outs/obj001_multi_InvRes.csv");
        Eigen::MatrixXcd modelComp;
        modelComp.resize(octree.modelSize, 2);
        modelComp.block(0, 0, octree.modelSize, 1) = XReal;
        modelComp.block(0, 1, octree.modelSize, 1) = XOut;
        file2 << modelComp << std::endl;
        file2.close();
    }
    std::cout << "========================================" << std::endl;
    std::cout << "========!!!   Quest Clear   !!!=========" << std::endl;
    std::cout << "========================================" << std::endl;
}

void test_Obj001_multiPtMPI_localProcess_Inversion(OctreeVFEMmpi &octree, int &rank, int &size, bool &isRUNinversion){
    bool isSysmmetric=true;
    while (1){// 其他进程接收任务
        int task;
        MPI_Status status;
        int root = 0;
        int tagIcan = 0;
        //等待任务
        MPI_Bcast(&task, 1, MPI_INT, root, MPI_COMM_WORLD);
        if (task == 1 || task==2) {//run 并行任务
            octree.runPredictionParallel(true, task==2);
        }else if (task == -1) {//初始化mumps
            break;
        }else if (task == 3) {//同步仿真源和位置参数
            octree.gatherSimulationInfo();
        }else if (task == 4) {//同步模型参数
            octree.gatherModelInfo();
        }else if (task == -11 || task == -10) {//反演协同//-10对称矩阵，-11非对称矩阵
            NewtonInvOnce_MPI_local(task==-10);
        }else{
            continue;
        }
    }
    printf("Process %d finished.\n", rank);
}

int main(int argc, char** argv) {
    //===============================================================
    // spd logger 创建一个文件输出目标 #include "spdlog/sinks/basic_file_sink.h"
    auto file_sink = std::make_shared<spdlog::sinks::basic_file_sink_mt>("logs/GeophysicsExample001-log.log", true);
    // 创建一个控制台输出目标 #include "spdlog/sinks/stdout_color_sinks.h"
    auto console_sink = std::make_shared<spdlog::sinks::stdout_color_sink_mt>();
    // 创建一个日志记录器，将文件输出目标和控制台输出目标都传递给它
    auto my_logger = std::make_shared<spdlog::logger>(GLOBAL_LOGGER_JINTAI, spdlog::sinks_init_list{file_sink, console_sink});
    my_logger->set_pattern("[%n] [%Y-%m-%d %H:%M:%S.%e] [%l] [%t]  %v");
    my_logger->set_level(spdlog::level::trace);
    spdlog::flush_every(std::chrono::seconds(1)); // 定期刷新日志缓冲区
    my_logger->flush_on(spdlog::level::trace); 
    spdlog::register_logger(my_logger);
    //===============================================================
    //MPI INFO
    int rank, size;
    MPI_Init(NULL, NULL);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    //===============================================================
    //info
    if (rank==0){
        my_logger->info("================================================================");
        my_logger->info("==========               NEW MPI RUN               =============");
        my_logger->info("================================================================");
        my_logger->info("手动设置IE高斯积分点数? MANUAL_GAUSS_INTEGRAL_PTNUM: {}", MANUAL_GAUSS_INTEGRAL_PTNUM?MANUAL_GAUSS_INTEGRAL_PTNUM:false);
        my_logger->info("模型单元只设置非空气? MODEL_IS_ONLY_NOT_AIR: {}", MODEL_IS_ONLY_NOT_AIR);
        my_logger->info("使用Hpz进行归一化? ALWAYSE_USE_HPZ_TO_NOMALIZE: {}", ALWAYSE_USE_HPZ_TO_NOMALIZE);
        
    }//end if (rank==0)
    //===============================================================
    bool mpiDebug=false;
    bool runINV =false;//是否进行反演
    uint64_t EMIconfigure=0;
    if (argc > 1){
        EMIconfigure = std::stoull(argv[1]);
        if (rank==0) my_logger->info("EMIconfigure: {}", EMIconfigure);
        if (rank==0) my_logger->info("EMIconfigure: 0 for HCP1.0, 1 for PERPx1.1, 2 for HCP2.0, 3 for PERPx2.1");
    }
    for (int i = 2; i < argc; ++i) {
        if (std::string(argv[i]) == "--inv") {
            runINV = true;
        } else if (std::string(argv[i]) == "--debug") {
            mpiDebug = true;
        }
    }
    while(mpiDebug) {
        Sleep(1000);
    }

    //===============================================================
    //参数
    bool isNewPlan=true;
    bool runLOOP = false;
    bool isEvalAdjoint=true;
    //===============================================================
    //生成网格
    double halfXYZ = 1.0*std::pow(2,10);
    vec3 halfSize(halfXYZ, halfXYZ, halfXYZ);
    vec3 center(0., 0., 0.);
    int64_t maxDepth=20;//6
    int64_t minDepth=4;
    OctreeVFEMmpi octree(center, 0.1, halfSize, maxDepth, minDepth);
    octree.logger = spdlog::get(GLOBAL_LOGGER_JINTAI);
    //设置网格
    // makeOctree_Figure4(octree);
    makeOctree_example3d01(octree);
    // makeOctree_example3d02(octree);
    if (rank == 0) {
        my_logger->info("================================================================");
        my_logger->info("==========               QUEST START               =============");
        my_logger->info("================================================================");
        my_logger->info("执行反演？ runINV: {}", runINV);
        test_Obj001_multiPtMPI_hostProcess_inversion(octree, runINV, EMIconfigure);
    }else{
        test_Obj001_multiPtMPI_localProcess_Inversion(octree, rank, size, runINV);
    }
    if (rank == 0) {//终止其他节点的循环
        int tagForThem =0;
        int task = -1;
        MPI_Bcast(&task, 1, MPI_INT, 0, MPI_COMM_WORLD);
    }
    MPI_Finalize();
    return 0;
}

