#include <iostream>
#include <fstream>
#include <cassert>
#include <cmath>
#include "E:\\Documents\\Auther_JintaiPhD\\code\\VFEM\\src\\Octree.cpp"
#include "E:\Documents\Auther_JintaiPhD\code\VFEM\tests\test_inversion.hpp"
#define GroundXYrange 140

void testMap(Eigen::Map<Eigen::Matrix2d> matA, int x) {
    matA(0,0)=x;
}
COMPLEX128_t cellEC_Halfspace(double x, double y, double z) {
    if (z<0)
    {   return 1e-9;
    }else{
        return 0.01;
    }
}
double groundRange(double x, double y, double z) {
    double R = std::sqrt(x*x+y*y);
    if (R<160 && z>0 && z<6){
        return -1;
    }else{
        return 1;
    }
}
double obj001(double x, double y, double z) {
    if(x>-10 && x<10 && y>-100 && y<100 && z>50 && z<125){
        return -1;
    }else{
        return 1;
    }
}

double gR_halfspace001(double x, double y, double z) {
    double R = std::sqrt(x*x+y*y);
    if (R<100 && z>-6 && z<100){
        return -1;
    }else{
        return 1;
    }
}
double gR_halfspace002(double x, double y, double z) {
    double R = std::sqrt(x*x+y*y);
    if (R<50 && z>-6 && z<40){
        return -1;
    }else{
        return 1;
    }
}

double gR_halfspace003(double x, double y, double z) {
    double R = std::sqrt(x*x+y*y);
    if (R<50 && z>-5 && z<5){
        return -1;
    }else{
        return 1;
    }
}

double sourceDiv(double x, double y, double z) {
    double R = std::sqrt(x*x+y*y);
    if (R<10 && z>-35 && z<-25){
        return -1;
    }else{
        return 1;
    }
}

double sourceDiv_obj001(double x, double y, double z) {
    if (x>-160 &&x<160 && y>-20 &&y<20 && z>-25 && z<-15){
        return -1;
    }else{
        return 1;
    }
}

double depthOfLoc(double x, double y, double z) {
    double R = std::sqrt(x*x+y*y+z*z);
    if(R<100 && z<3 && z> -3){
        return 9;
    }else if((R<100 && z<10 && z> -3)){
        return 7;
    }else if(R<300 && z>0){
        return -R/80+10;
    }else{
        return 5;
    }
}

double embededCircleRange(double x, double y, double z) {
    double R  = std::sqrt((x-0)*(x-0)+(y-0)*(y-0)+(z-0)*(z-0));
    return R-300;
}

COMPLEX128_t cellEC_obj001(double x, double y, double z) {
    if(x>-10 && x<10 && y>-100 && y<100 && z>50 && z<125)
    {   
        return 1.0;
    }else if(z>0){
        return 0.01;
    }else{
        return 1e-6;
    }
}

void test_Obj001(bool isNewPlan, bool runLoop) {
    double halfXYZ = 1.25*std::pow(2,10);
    vec3 halfSize(halfXYZ, halfXYZ, halfXYZ);
    vec3 center(0., 0., 0.);
    int64_t maxDepth=20;//6
    int64_t minDepth=4;
    OctreeVFEM octree(center, 1e-6, halfSize, maxDepth, minDepth);

    double rangeXYZ[6]={-160, 160, -20, 20, -5, 5};
    octree.subdivideWithMetralFunc((uint64_t)9,(uint64_t)9, 0.01, rangeXYZ, 6, groundRange);

    double rangeObj001[6]={-10, 10,-100,100, 50, 125};
    octree.subdivideWithMetralFunc((uint64_t)9,(uint64_t)9, 1.0, rangeObj001, 6, obj001);

    double rangeSource[6]={-160, 160, -5, 5, -25,-15};
    octree.subdivideWithMetralFunc((uint64_t)9,(uint64_t)9, 1e-6, rangeSource, 6, sourceDiv_obj001);

    octree.subdivideByECcheck(1e-2, maxDepth, 2);
    octree.subdivideBalanced();
    //==========================================
    //矢量有限元计算测试
    //==========================================
    octree.setMetrialWithFunc(cellEC_obj001); 
    if (isNewPlan){
        octree.updateIndex();
    }else{
        octree.updateTotalLeafEdgeIndex();
    }    
    char *outGrid = "E:/Documents/Auther_JintaiPhD/code/VFEM/tests/outs/testOctree.vtk";
    octree.toVTKFile(outGrid);
    std::cout<<"outGrid is:"<<outGrid<<std::endl;

    std::vector<double> freqs;
    freqs.push_back(900);
    bool isMagDipoleSource=true;
    bool evalMagField=false;
    double magMoment=1.0;
    
    octree.setSource(
        Eigen::Vector3d(0, 0, -20),
        Eigen::Vector3d(0, 0, 1),
        magMoment, isMagDipoleSource, freqs);
    COMPLEX128_t backgroudEC=1e-6;
    octree.setBackgroundEC(backgroudEC);
    bool IsSymmetric=true;
    if (isNewPlan){
        octree.checkConstrain();
        octree.evalSystemPrimaryField_MagSource(evalMagField);
        octree.assembleSystemMatrx_new(IsSymmetric);
    }else{
        // octree.applyBoundaryCondition();
        octree.checkConstrain();
        octree.evalSystemPrimaryField_MagSource(evalMagField);
        octree.assembleSystemMatrx(IsSymmetric);
    }
    octree.solveWithMUMPS(IsSymmetric, true);
    double underGroundTarget[3] = {7.5, 1.0, 30};
    double airTarget[3] = {10, 0, -20};
    COMPLEX128_t outField[3];
    octree.eval_Ep(underGroundTarget,3, outField,3);
    
    std::cout << "========================================" << std::endl;
    std::cout << "==========!!  Source Info  !!===========" << std::endl;
    std::cout << "========================================" << std::endl;
    printf("sourceLoc: (%.1f, %.1f, %.1f)\n", octree.sourceDipoleLoc[0], octree.sourceDipoleLoc[1], octree.sourceDipoleLoc[2]);
    printf("sourceDir: (%.1f, %.1f, %.1f)\n", octree.sourceDipoleDir[0], octree.sourceDipoleDir[1], octree.sourceDipoleDir[2]);
    printf("sourceMag: %.1f, frequency:%.1f\n", octree.magMoment, octree.sourceFreqs.back());

    std::cout << "========================================" << std::endl;
    std::cout << "=====!!!!   Air Target Test   !!!!======" << std::endl;
    std::cout << "========================================" << std::endl;
    double integralZone[6] = {-600, 600, -600, 600, 0, 400};
    if (isNewPlan){
        octree.eval_Hs_integral_new(airTarget,3, outField,3, integralZone[0],integralZone[1],integralZone[2],integralZone[3],integralZone[4],integralZone[5]);
    }else{
        octree.eval_Hs_integral(airTarget,3, outField,3, integralZone[0],integralZone[1],integralZone[2],integralZone[3],integralZone[4],integralZone[5]);
    }
    printf("airTarget: (%.1f, %.1f, %.1f)\n", airTarget[0], airTarget[1], airTarget[2]);
    printf("integral Zone: (%.1f~%.1f,%.1f~%.1f, %.1f~%.1f)\n",
    integralZone[0],integralZone[1],integralZone[2],integralZone[3],integralZone[4],integralZone[5]);
    std::cout<<"outField Hs:"<<Eigen::Vector3cd(outField[0], outField[1], outField[2]).transpose()<<std::endl;
    if (isNewPlan){
        octree.eval_PPM_new(airTarget,3, outField,3, integralZone[0],integralZone[1],integralZone[2],integralZone[3],integralZone[4],integralZone[5]);
    }else{
        octree.eval_PPM(airTarget,3, outField,3, integralZone[0],integralZone[1],integralZone[2],integralZone[3],integralZone[4],integralZone[5]);
    }
    std::cout<<"outPPM:"<<Eigen::Vector3cd(outField[0], outField[1], outField[2]).transpose()<<std::endl;
    //out to .csv
    if(runLoop){
        FILE* fp = fopen("E:/Documents/Auther_JintaiPhD/code/VFEM/tests/outs/obj001.csv", "w");
        if(isNewPlan){
            printf("new Index plan (simple)\n");
        }else{
            printf("old Index plan (complex)\n");
        }
        fprintf(fp, "x,real(Hx)(ppm),imag(Hx)(ppm),real(Hy)(ppm),imag(Hy)(ppm),real(Hz)(ppm),imag(Hz)(ppm)\n");
        double xLoc = -150.0;
        for(int i=0; i<31; i++){
            octree.setSource(
            Eigen::Vector3d(xLoc+i*10.0, 0, -20), Eigen::Vector3d(0, 0, 1),magMoment, isMagDipoleSource, freqs);
            airTarget[0] = xLoc+i*10.0 +10;
            integralZone[0] = -600+xLoc+i*10.0;
            integralZone[1] = 600+xLoc+i*10.0;
            if (isNewPlan){
                octree.checkConstrain();
                octree.evalSystemPrimaryField_MagSource(evalMagField);
                octree.assembleSystemMatrx_new(IsSymmetric);
                octree.solveWithMUMPS(IsSymmetric, false);
                octree.eval_PPM_new(airTarget, 3, outField,3,
                            integralZone[0],integralZone[1],
                            integralZone[2],integralZone[3],
                            integralZone[4],integralZone[5]);
            }else{
                octree.applyBoundaryCondition();
                octree.evalSystemPrimaryField_MagSource(evalMagField);
                octree.assembleSystemMatrx(IsSymmetric);
                octree.solveWithMUMPS(IsSymmetric, false);
                octree.eval_PPM(airTarget, 3, outField,3,
                            integralZone[0],integralZone[1],
                            integralZone[2],integralZone[3],
                            integralZone[4],integralZone[5]);
            }    
            fprintf(fp, "%5.1f, %8.2f, %8.2f, %8.2f, %8.2f, %8.2f, %8.2f\n", xLoc+i*10.0+5.0, outField[0].real(), outField[0].imag(),outField[1].real(), outField[1].imag(), outField[2].real(), outField[2].imag());
            printf("PPM: %5.1f, %8.2f, %8.2f, %8.2f, %8.2f, %8.2f, %8.2f\n", xLoc+i*10.0+5.0, outField[0].real(), outField[0].imag(),outField[1].real(), outField[1].imag(), outField[2].real(), outField[2].imag());
        }
        fclose(fp);
    }//endif run loop
    std::cout << "========================================" << std::endl;
    std::cout << "========!!!   Quest Clear   !!!=========" << std::endl;
    std::cout << "========================================" << std::endl;
}

void test_HalfSpace_new(bool isNewPlan, bool runLOOP){
    double halfXYZ = 1.25*std::pow(2,10);
    vec3 halfSize(halfXYZ, halfXYZ, halfXYZ);
    vec3 center(0., 0., 0.);
    int64_t maxDepth=20;//6
    int64_t minDepth=4;
    OctreeVFEM octree(center, 1e-9, halfSize, maxDepth, minDepth);


    octree.subdivideBalanced();
    double rangeXYZ[6]={-100, 100, -100, 100, -10, 100};
    octree.subdivideWithMetralFunc((uint64_t)8, (uint64_t)8, 0.01, rangeXYZ, 6, gR_halfspace001);
    double rangeXYZ2[6]={-50, 50, -50, 50, 0, 40};
    octree.subdivideWithMetralFunc((uint64_t)10,(uint64_t)10, 0.01, rangeXYZ2, 6, gR_halfspace002);
    double rangeXYZ3[6]={-50, 50, -50, 50, -5, 5};
    octree.subdivideWithMetralFunc((uint64_t)11,(uint64_t)11, 0.01, rangeXYZ3, 6, gR_halfspace003);
    double rangeSource[6]={-10, 10, -10, 10, -35, -25};
    octree.subdivideWithMetralFunc((uint64_t)11,(uint64_t)11, 1e-9, rangeSource, 6, sourceDiv);
    octree.subdivideByECcheck(1e-2, maxDepth, 2);
    octree.subdivideBalanced();
    //==========================================
    //矢量有限元计算测试
    //==========================================
    octree.setMetrialWithFunc(cellEC_Halfspace); 
    // VFEM
    if(isNewPlan){
        octree.updateIndex();
    }else{
        octree.updateTotalLeafEdgeIndex();
    }
    char *outGrid = "E:/Documents/Auther_JintaiPhD/code/VFEM/tests/outs/testOctree.vtk";
    octree.toVTKFile(outGrid);
    std::cout<<"outGrid is:"<<outGrid<<std::endl;

    std::vector<double> freqs;
    freqs.push_back(10000);
    bool isMagDipoleSource=true;
    bool evalMagField=false;
    double magMoment=1.0;
    octree.setSource(
        Eigen::Vector3d(0, 0, -30), Eigen::Vector3d(0, 0, 1), magMoment, isMagDipoleSource, freqs);
    COMPLEX128_t backgroudEC=1e-9;
    octree.setBackgroundEC(backgroudEC);

    std::cout << "========================================" << std::endl;
    std::cout << "==========!!  Source Info  !!===========" << std::endl;
    std::cout << "========================================" << std::endl;
    printf("sourceLoc: (%.1f, %.1f, %.1f)\n", octree.sourceDipoleLoc[0], octree.sourceDipoleLoc[1], octree.sourceDipoleLoc[2]);
    printf("sourceDir: (%.1f, %.1f, %.1f)\n", octree.sourceDipoleDir[0], octree.sourceDipoleDir[1], octree.sourceDipoleDir[2]);
    printf("sourceMag: %.1f, frequency:%.1f\n", octree.magMoment, octree.sourceFreqs.back());

    bool IsSymmetric=true;
    double underGroundTarget[3] = {7.5, 1.0, 7};
    double airTarget[3] = {10, 0, -30};
    COMPLEX128_t outField[3], groundEp[3], groundEs[3], outPPM[3];
    double integralZone[6] = {-600, 600, -600, 600, 0, 400};
    octree.eval_Ep(underGroundTarget,3, groundEp,3);
#if true
    if(isNewPlan){
        freqs.push_back(10000.0);
        octree.setSource(Eigen::Vector3d(0, 0, -30), Eigen::Vector3d(0, 0, 1), magMoment, isMagDipoleSource, freqs);
        octree.checkConstrain();
        octree.evalSystemPrimaryField_MagSource(evalMagField);
        octree.assembleSystemMatrx_new(IsSymmetric);
        octree.solveWithMUMPS(IsSymmetric, true);
        octree.eval_Es_new(underGroundTarget, 3, groundEs,3);
        octree.eval_PPM_new(airTarget,3, outPPM,3,
                    integralZone[0],integralZone[1],
                    integralZone[2],integralZone[3],
                    integralZone[4],integralZone[5]);
    }else{
        freqs.push_back(10000.0);
        octree.setSource(Eigen::Vector3d(0, 0, -30), Eigen::Vector3d(0, 0, 1), magMoment, isMagDipoleSource, freqs);
        octree.checkConstrain();
        octree.evalSystemPrimaryField_MagSource(evalMagField);
        octree.assembleSystemMatrx(IsSymmetric);
        octree.solveWithMUMPS(IsSymmetric, true);
        octree.eval_Es(underGroundTarget,3, groundEs,3);
        octree.eval_Hs_integral(airTarget,3, outField,3,
                            integralZone[0],integralZone[1],integralZone[2],integralZone[3],integralZone[4],integralZone[5]);
        octree.eval_PPM(airTarget,3, outPPM,3, integralZone[0],integralZone[1],integralZone[2],integralZone[3],integralZone[4],integralZone[5]);
    }
    std::cout << "========================================" << std::endl;
    std::cout << "====!!  Underground Target Test  !!=====" << std::endl;
    std::cout << "========================================" << std::endl;
    printf("groundTarget: (%.1f, %.1f, %.1f)\n", underGroundTarget[0], underGroundTarget[1], underGroundTarget[2]);
    std::cout<<"ground Ep:"<<Eigen::Vector3cd(groundEp[0], groundEp[1], groundEp[2]).transpose()<<std::endl;
    std::cout<<"ground Es:"<<Eigen::Vector3cd(groundEs[0], groundEs[1], groundEs[2]).transpose()<<std::endl;
    std::cout<<"地下empymod二次场E: (1.304507221635456e-08-4.993213442586245e-09j)\n地下  cyFEM二次场Ex: (1.307371408479194e-08-5.074817710080424e-09j)"<<std::endl;
    std::cout << "========================================" << std::endl;
    std::cout << "=====!!!!   Air Target Test   !!!!======" << std::endl;
    std::cout << "========================================" << std::endl;
    printf("airTarget: (%.1f, %.1f, %.1f)\n", airTarget[0], airTarget[1], airTarget[2]);
    printf("integral Zone: (%.1f~%.1f,%.1f~%.1f, %.1f~%.1f)\n",
    integralZone[0],integralZone[1],integralZone[2],integralZone[3],integralZone[4],integralZone[5]);
    std::cout<<"airTarget Hs:"<<Eigen::Vector3cd(outField[0], outField[1], outField[2]).transpose()<<std::endl;
    std::cout<<"目标点empymod二次场Hz: (-5.988641930467777e-08-8.829106081853979e-08j)\n目标点  cyFEM二次场Hz: (-5.6664215574510945e-08-8.71693863458717e-08j)"<<std::endl;
    std::cout<<"outPPM:"<<Eigen::Vector3cd(outPPM[0], outPPM[1], outPPM[2]).transpose()<<std::endl;
    octree.eval_Hs(airTarget,3, outField,3);
    std::cout<<"直接插值Hs:"<<Eigen::Vector3cd(outField[0], outField[1], outField[2]).transpose()<<std::endl;
#endif

    if (runLOOP){
    FILE* fp = fopen("E:/Documents/Auther_JintaiPhD/code/VFEM/tests/outs/halfSpace.csv", "w");
    if(isNewPlan){
        printf("new Index plan (simple)\n");
    }else{
        printf("old Index plan (complex)\n");
    }
    fprintf(fp, "freq(Hz),real(Hx)(ppm),imag(Hx)(ppm),real(Hy)(ppm),imag(Hy)(ppm),real(Hz)(ppm),imag(Hz)(ppm)\n");
    double base = 10.0; // 对数的底数
    double start = 2.0; // 起始指数
    double step = 0.15;  // 指数的步长
    double end = 5.0+step;   // 结束指数
    // double start = 4.0; // 起始指数
    // double step = 1.0;  // 指数的步长
    // double end = 4.0+step;   // 结束指数
    for(double i=start; i<end; i+=step){
        freqs.push_back(std::pow(base, i));
        octree.setSource(Eigen::Vector3d(0, 0, -30), Eigen::Vector3d(0, 0, 1), magMoment, isMagDipoleSource, freqs);
        if (isNewPlan){
            octree.checkConstrain();
            octree.evalSystemPrimaryField_MagSource(evalMagField);
            octree.assembleSystemMatrx_new(IsSymmetric);
            octree.solveWithMUMPS(IsSymmetric, false);
            octree.eval_PPM_new(airTarget, 3, outField,3,
                        integralZone[0],integralZone[1],
                        integralZone[2],integralZone[3],
                        integralZone[4],integralZone[5]);
        }else{
            octree.checkConstrain();
            octree.evalSystemPrimaryField_MagSource(evalMagField);
            octree.assembleSystemMatrx(IsSymmetric);
            octree.solveWithMUMPS(IsSymmetric, false);
            octree.eval_PPM(airTarget, 3, outField,3,
                        integralZone[0],integralZone[1],
                        integralZone[2],integralZone[3],
                        integralZone[4],integralZone[5]);
        }    
        // fprintf(fp, "%8.1f, %8.2f, %8.2f, %8.2f, %8.2f, %8.2f, %8.2f\n", std::pow(base, i), outField[0].real(), outField[0].imag(),outField[1].real(), outField[1].imag(), outField[2].real(), outField[2].imag());
        printf("PPM: %8.1f, %8.2f, %8.2f, %8.2f, %8.2f, %8.2f, %8.2f\n", std::pow(base, i), outField[0].real(), outField[0].imag(),outField[1].real(), outField[1].imag(), outField[2].real(), outField[2].imag());
    }
    fclose(fp);
    }
    std::cout << "========================================" << std::endl;
    std::cout << "========!!!   Quest Clear   !!!=========" << std::endl;
    std::cout << "========================================" << std::endl;
}

void test_HalfSpace_multi(bool isNewPlan, bool runLoop, bool isEvalAdjoint){
    double halfXYZ = 1.25*std::pow(2,10);
    vec3 halfSize(halfXYZ, halfXYZ, halfXYZ);
    vec3 center(0., 0., 0.);
    int64_t maxDepth=20;//6
    int64_t minDepth=4;
    OctreeVFEM octree(center, 1e-9, halfSize, maxDepth, minDepth);


    octree.subdivideBalanced();
    double rangeXYZ[6]={-100, 100, -100, 100, -10, 100};
    octree.subdivideWithMetralFunc((uint64_t)8, (uint64_t)8, 0.01, rangeXYZ, 6, gR_halfspace001);
    double rangeXYZ2[6]={-50, 50, -50, 50, 0, 40};
    octree.subdivideWithMetralFunc((uint64_t)10,(uint64_t)10, 0.01, rangeXYZ2, 6, gR_halfspace002);
    double rangeXYZ3[6]={-50, 50, -50, 50, -5, 5};
    octree.subdivideWithMetralFunc((uint64_t)11,(uint64_t)11, 0.01, rangeXYZ3, 6, gR_halfspace003);
    double rangeSource[6]={-10, 10, -10, 10, -35, -25};
    octree.subdivideWithMetralFunc((uint64_t)11,(uint64_t)11, 1e-9, rangeSource, 6, sourceDiv);
    octree.subdivideByECcheck(1e-2, maxDepth, 2);
    octree.subdivideBalanced();
    //==========================================
    //矢量有限元计算测试
    //==========================================
    octree.setMetrialWithFunc(cellEC_Halfspace); 
    // VFEM
    if(isNewPlan){
        octree.updateIndex();
    }else{
        octree.updateTotalLeafEdgeIndex();
    }
    char *outGrid = "E:/Documents/Auther_JintaiPhD/code/VFEM/tests/outs/testOctree.vtk";
    octree.toVTKFile(outGrid);
    std::cout<<"outGrid is:"<<outGrid<<std::endl;

    uint64_t nPt = 1;
    uint64_t nFreqs = 1;
    if (runLoop){
        nPt=1;
        nFreqs=21;
    }
    double *multiSource_Loc = new double[3*nPt]{0.0};
    double *multiSource_Dir = new double[3*nPt]{0.0};
    double *multiTarget_Loc = new double[3*nPt]{0.0};
    double *multiTarget_Dir = new double[3*nPt]{0.0};
    int *multiSource_IsMagDipole = new int[nPt]{1};

    for(uint64_t i=0; i<nPt; i++){
        multiSource_Loc[3*i+0] = 0.0;//x
        multiSource_Loc[3*i+1] = 0.0;//y
        multiSource_Loc[3*i+2] = -30.0;//z

        multiSource_Dir[3*i+0] = 0.0;//x
        multiSource_Dir[3*i+1] = 0.0;//y
        multiSource_Dir[3*i+2] = 1.0;//z

        multiTarget_Loc[3*i+0] = 10.0;//x
        multiTarget_Loc[3*i+1] = 0.0;//y
        multiTarget_Loc[3*i+2] = -30.0;//z

        multiTarget_Dir[3*i+0] = 0.0;//x
        multiTarget_Dir[3*i+1] = 0.0;//y
        multiTarget_Dir[3*i+2] = 1.0;//z

        multiSource_IsMagDipole[i] = (int)true;
    }
    //==========================================
    octree.setMultiPointInfo(Eigen::Map<Eigen::MatrixXd> (multiSource_Loc, 3, nPt),
                        Eigen::Map<Eigen::MatrixXd> (multiSource_Dir, 3, nPt),
                        Eigen::Map<Eigen::MatrixXd> (multiTarget_Loc, 3, nPt),
                        Eigen::Map<Eigen::MatrixXd> (multiTarget_Dir, 3, nPt),
                        Eigen::Map<Eigen::MatrixXi> (multiSource_IsMagDipole, 1, nPt));
    
    double *multi_momentForEachSource = new double[nFreqs]{1.0};
    double *multi_freqsForEachSource = new double[nFreqs]{10000.0};
    if (runLoop){
        double base = 10.0; // 对数的底数
        double start = 2.0; // 起始指数
        double step = 0.15;  // 指数的步长
        double end = 5.0+step;   // 结束指数
        int index=0;
        for(double i=start; i<end; i+=step){
            multi_freqsForEachSource[index] = std::pow(base, i);
            multi_momentForEachSource[index] = 1.0;
            index++;
        }
    }
    octree.setInfoForEachSource(Eigen::Map<Eigen::MatrixXd> (multi_momentForEachSource, 1, nFreqs),
                            Eigen::Map<Eigen::MatrixXd> (multi_freqsForEachSource, 1, nFreqs));
    octree.setBackgroundEC(1e-6);
    octree.setIntegralRangeForMultiPoint(-600, 600, -600, 600, 0, 400);//x_min, x_max, y_min, y_max, z_min, z_max
    bool IsSymmetric=true;
    octree.runMultiPointSimulation(IsSymmetric, isEvalAdjoint);
    COMPLEX128_t *outField = new COMPLEX128_t[3*nPt*nFreqs];
    octree.getSimulationRes(Eigen::Map<Eigen::MatrixXcd> (outField, 3, nPt*nFreqs));
    Eigen::Map<Eigen::MatrixXcd> outFieldMat(outField, 3, nPt*nFreqs);
    std::cout<<"outField is:\n"<<outFieldMat.transpose()<<std::endl;

    //savetoCSV
    if (runLoop){
        FILE* fp = fopen("E:/Documents/Auther_JintaiPhD/code/VFEM/tests/outs/halfSpace_multi.csv", "w");
        fprintf(fp, "freq(Hz),real(Hx)(ppm),imag(Hx)(ppm),real(Hy)(ppm),imag(Hy)(ppm),real(Hz)(ppm),imag(Hz)(ppm)\n");
        for (uint64_t idPt = 0; idPt < nPt; idPt++){
            for (uint64_t idFreq = 0; idFreq < nFreqs; idFreq++){
                fprintf(fp, "%5.1f, %8.2f, %8.2f, %8.2f, %8.2f, %8.2f, %8.2f\n",
                multi_freqsForEachSource[idFreq],
                outField[3*(idPt*nFreqs+idFreq)+ 0].real(), outField[3*(idPt*nFreqs+idFreq)+  0].imag(),
                outField[3*(idPt*nFreqs+idFreq)+  1].real(), outField[3*(idPt*nFreqs+idFreq)+  1].imag(),
                outField[3*(idPt*nFreqs+idFreq)+  2].real(), outField[3*(idPt*nFreqs+idFreq)+  2].imag());
                printf("PPM: %5.1f, %8.2f, %8.2f, %8.2f, %8.2f, %8.2f, %8.2f\n",
                multi_freqsForEachSource[idFreq],
                outField[3*(idPt*nFreqs+idFreq)+ 0].real(), outField[3*(idPt*nFreqs+idFreq)+  0].imag(),
                outField[3*(idPt*nFreqs+idFreq)+  1].real(), outField[3*(idPt*nFreqs+idFreq)+  1].imag(),
                outField[3*(idPt*nFreqs+idFreq)+  2].real(), outField[3*(idPt*nFreqs+idFreq)+  2].imag());
            }
        }
        fclose(fp);
    }    
    std::cout << "========================================" << std::endl;
    std::cout << "========!!!   Quest Clear   !!!=========" << std::endl;
    std::cout << "========================================" << std::endl;
    delete[] multiTarget_Dir;
    delete[] multiSource_IsMagDipole;
    delete[] multiSource_Dir;
    delete[] multiSource_Loc;
    delete[] multiTarget_Loc;
    delete[] multi_momentForEachSource;
    delete[] multi_freqsForEachSource;
    delete[] outField;
}

void test_Obj001_multiPt(bool isNewPlan, bool runLoop, bool isEvalAdjoint) {
    double halfXYZ = 1.25*std::pow(2,10);
    vec3 halfSize(halfXYZ, halfXYZ, halfXYZ);
    vec3 center(0., 0., 0.);
    int64_t maxDepth=20;//6
    int64_t minDepth=4;
    OctreeVFEM octree(center, 1e-6, halfSize, maxDepth, minDepth);

    double rangeXYZ[6]={-160, 160, -20, 20, -5, 5};
    octree.subdivideWithMetralFunc((uint64_t)9,(uint64_t)9, 0.01, rangeXYZ, 6, groundRange);

    double rangeObj001[6]={-10, 10,-100,100, 50, 125};
    octree.subdivideWithMetralFunc((uint64_t)9,(uint64_t)9, 1.0, rangeObj001, 6, obj001);

    double rangeSource[6]={-160, 160, -5, 5, -25,-15};
    octree.subdivideWithMetralFunc((uint64_t)9,(uint64_t)9, 1e-6, rangeSource, 6, sourceDiv_obj001);

    octree.subdivideByECcheck(1e-2, maxDepth, 2);
    octree.subdivideBalanced();
    //==========================================
    //矢量有限元计算测试
    //==========================================
    octree.setMetrialWithFunc(cellEC_obj001); 
    if (isNewPlan){
        octree.updateIndex();
    }else{
        octree.updateTotalLeafEdgeIndex();
    }
    char *outGrid = "E:/Documents/Auther_JintaiPhD/code/VFEM/tests/outs/testOctree.vtk";
    octree.toVTKFile(outGrid);
    std::cout<<"outGrid is:"<<outGrid<<std::endl;

    uint64_t nPt = 1;
    uint64_t nFreqs = 1;
    if (runLoop){
        nPt=31;
    }
    double *multiSource_Loc = new double[3*nPt]{0.0};
    double *multiSource_Dir = new double[3*nPt]{0.0};
    double *multiTarget_Loc = new double[3*nPt]{0.0};
    double *multiTarget_Dir = new double[3*nPt]{0.0};
    int *multiSource_IsMagDipole = new int[nPt]{1};

    for(uint64_t i=0; i<nPt; i++){
        multiSource_Loc[3*i+0] = 0.0;//x
        if (runLoop) multiSource_Loc[3*i+0] = -150.0+10*i;//x
        multiSource_Loc[3*i+1] = 0.0;//y
        multiSource_Loc[3*i+2] = -20.0;//z

        multiSource_Dir[3*i+0] = 0.0;//x
        multiSource_Dir[3*i+1] = 0.0;//y
        multiSource_Dir[3*i+2] = 1.0;//z

        multiTarget_Loc[3*i+0] = 10.0;//x
        if (runLoop) multiTarget_Loc[3*i+0] = -150.0+10*i+10.0;//x
        multiTarget_Loc[3*i+1] = 0.0;//y
        multiTarget_Loc[3*i+2] = -20.0;//z

        multiTarget_Dir[3*i+0] = 0.0;//x
        multiTarget_Dir[3*i+1] = 0.0;//y
        multiTarget_Dir[3*i+2] = 1.0;//z

        multiSource_IsMagDipole[i] = (int)true;
    }
    //==========================================
    octree.setMultiPointInfo(Eigen::Map<Eigen::MatrixXd> (multiSource_Loc, 3, nPt),
                        Eigen::Map<Eigen::MatrixXd> (multiSource_Dir, 3, nPt),
                        Eigen::Map<Eigen::MatrixXd> (multiTarget_Loc, 3, nPt),
                        Eigen::Map<Eigen::MatrixXd> (multiTarget_Dir, 3, nPt),
                        Eigen::Map<Eigen::MatrixXi> (multiSource_IsMagDipole, 1, nPt));
    
    double *multi_momentForEachSource = new double[nFreqs]{1.0};
    double *multi_freqsForEachSource = new double[nFreqs]{900.0};
    octree.setInfoForEachSource(Eigen::Map<Eigen::MatrixXd> (multi_momentForEachSource, 1, nFreqs),
                            Eigen::Map<Eigen::MatrixXd> (multi_freqsForEachSource, 1, nFreqs));
    octree.setBackgroundEC(1e-6);
    octree.setIntegralRangeForMultiPoint(-600, 600, -600, 600, 0, 400);//x_min, x_max, y_min, y_max, z_min, z_max
    bool IsSymmetric=true;
    octree.runMultiPointSimulation(IsSymmetric, isEvalAdjoint);
    COMPLEX128_t *outField = new COMPLEX128_t[3*nPt*nFreqs];
    octree.getSimulationRes(Eigen::Map<Eigen::MatrixXcd> (outField, 3, nPt*nFreqs));
    Eigen::Map<Eigen::MatrixXcd> outFieldMat(outField, 3, nPt*nFreqs);
    std::cout<<"outField is:\n"<<outFieldMat.transpose()<<std::endl;

    //savetoCSV
    if (runLoop){
        FILE* fp = fopen("E:/Documents/Auther_JintaiPhD/code/VFEM/tests/outs/obj001_multi.csv", "w");
        fprintf(fp, "x,real(Hx)(ppm),imag(Hx)(ppm),real(Hy)(ppm),imag(Hy)(ppm),real(Hz)(ppm),imag(Hz)(ppm)\n");
        for (uint64_t idPt = 0; idPt < nPt; idPt++){
            for (uint64_t idFreq = 0; idFreq < nFreqs; idFreq++){
                fprintf(fp, "%5.1f, %8.2f, %8.2f, %8.2f, %8.2f, %8.2f, %8.2f\n",
                -150+idPt*10.0+5.0, 
                outField[3*(idPt*nFreqs+idFreq)+ 0].real(), outField[3*(idPt*nFreqs+idFreq)+  0].imag(),
                outField[3*(idPt*nFreqs+idFreq)+  1].real(), outField[3*(idPt*nFreqs+idFreq)+  1].imag(),
                outField[3*(idPt*nFreqs+idFreq)+  2].real(), outField[3*(idPt*nFreqs+idFreq)+  2].imag());
                printf("PPM: %5.1f, %8.2f, %8.2f, %8.2f, %8.2f, %8.2f, %8.2f\n",
                -150+idPt*10.0+5.0, 
                outField[3*(idPt*nFreqs+idFreq)+ 0].real(), outField[3*(idPt*nFreqs+idFreq)+  0].imag(),
                outField[3*(idPt*nFreqs+idFreq)+  1].real(), outField[3*(idPt*nFreqs+idFreq)+  1].imag(),
                outField[3*(idPt*nFreqs+idFreq)+  2].real(), outField[3*(idPt*nFreqs+idFreq)+  2].imag());
            }
        }
        fclose(fp);
    }
    std::cout << "========================================" << std::endl;
    std::cout << "========!!!   Quest Clear   !!!=========" << std::endl;
    std::cout << "========================================" << std::endl;
    delete[] multiTarget_Dir;
    delete[] multiSource_IsMagDipole;
    delete[] multiSource_Dir;
    delete[] multiSource_Loc;
    delete[] multiTarget_Loc;
    delete[] multi_momentForEachSource;
    delete[] multi_freqsForEachSource;
    delete[] outField;
}


void test_Obj001_multiPt_obsData(bool isNewPlan, bool runLoop, bool isEvalAdjoint) {
    double halfXYZ = 1.25*std::pow(2,10);
    vec3 halfSize(halfXYZ, halfXYZ, halfXYZ);
    vec3 center(0., 0., 0.);
    int64_t maxDepth=20;//6
    int64_t minDepth=4;
    OctreeVFEM octree(center, 1e-6, halfSize, maxDepth, minDepth);

    double rangeXYZ[6]={-160, 160, -20, 20, -5, 5};
    octree.subdivideWithMetralFunc((uint64_t)9,(uint64_t)9, 0.01, rangeXYZ, 6, groundRange);

    double rangeObj001[6]={-10, 10,-100,100, 50, 125};
    octree.subdivideWithMetralFunc((uint64_t)9,(uint64_t)9, 1.0, rangeObj001, 6, obj001);

    double rangeSource[6]={-160, 160, -5, 5, -25,-15};
    octree.subdivideWithMetralFunc((uint64_t)9,(uint64_t)9, 1e-6, rangeSource, 6, sourceDiv_obj001);

    octree.subdivideByECcheck(1e-2, maxDepth, 2);
    octree.subdivideBalanced();
    //==========================================
    //矢量有限元计算测试
    //==========================================
    octree.setMetrialWithFunc(cellEC_obj001); 
    if (isNewPlan){
        octree.updateIndex();
    }else{
        octree.updateTotalLeafEdgeIndex();
    }
    char *outGrid = "E:/Documents/Auther_JintaiPhD/code/VFEM/tests/outs/testOctree.vtk";
    octree.toVTKFile(outGrid);
    std::cout<<"outGrid is:"<<outGrid<<std::endl;

    uint64_t nPt = 1;
    uint64_t nFreqs = 1;
    if (runLoop){
        nPt=31*31;
        nFreqs=3;
    }
    double *multiSource_Loc = new double[3*nPt]{0.0};
    double *multiSource_Dir = new double[3*nPt]{0.0};
    double *multiTarget_Loc = new double[3*nPt]{0.0};
    double *multiTarget_Dir = new double[3*nPt]{0.0};
    int *multiSource_IsMagDipole = new int[nPt]{1};

    double x,y;
    for(uint64_t i=0; i<nPt; i++){
        y = ((int)(i/31))*10-150;
        x = ((int)(i%31))*10-150;

        multiSource_Loc[3*i+0] = 0.0;//x
        multiSource_Loc[3*i+1] = 0.0;//y
        multiSource_Loc[3*i+2] = -20.0;//z
        if (runLoop) multiSource_Loc[3*i+0] = x;//x
        if (runLoop) multiSource_Loc[3*i+1] = y;//y


        multiSource_Dir[3*i+0] = 0.0;//x
        multiSource_Dir[3*i+1] = 0.0;//y
        multiSource_Dir[3*i+2] = 1.0;//z

        multiTarget_Loc[3*i+0] = 10.0;//x
        multiTarget_Loc[3*i+1] = 0.0;//y
        multiTarget_Loc[3*i+2] = -20.0;//z
        if (runLoop) multiTarget_Loc[3*i+0] = x+10;//x
        if (runLoop) multiTarget_Loc[3*i+1] = y;//y

        multiTarget_Dir[3*i+0] = 0.0;//x
        multiTarget_Dir[3*i+1] = 0.0;//y
        multiTarget_Dir[3*i+2] = 1.0;//z
        multiSource_IsMagDipole[i] = (int)true;
    }
    // Eigen::Map<Eigen::MatrixXd> matSLoc(multiSource_Loc, 3, nPt);
    // std::cout<<"matSLoc is:\n"<<matSLoc.transpose()<<std::endl;
    //==========================================
    octree.setMultiPointInfo(Eigen::Map<Eigen::MatrixXd> (multiSource_Loc, 3, nPt),
                        Eigen::Map<Eigen::MatrixXd> (multiSource_Dir, 3, nPt),
                        Eigen::Map<Eigen::MatrixXd> (multiTarget_Loc, 3, nPt),
                        Eigen::Map<Eigen::MatrixXd> (multiTarget_Dir, 3, nPt),
                        Eigen::Map<Eigen::MatrixXi> (multiSource_IsMagDipole, 1, nPt));
    
    double *multi_momentForEachSource = new double[nFreqs]{1.0};
    double *multi_freqsForEachSource = new double[nFreqs]{900.0};
    if (runLoop){
        multi_freqsForEachSource[0] = 900.0;
        multi_freqsForEachSource[1] = 5000.0;
        multi_freqsForEachSource[2] = 10000.0;
        multi_momentForEachSource[0] = 1.0;
        multi_momentForEachSource[1] = 1.0;
        multi_momentForEachSource[2] = 1.0;
    }
    octree.setInfoForEachSource(Eigen::Map<Eigen::MatrixXd> (multi_momentForEachSource, 1, nFreqs),
                            Eigen::Map<Eigen::MatrixXd> (multi_freqsForEachSource, 1, nFreqs));
    octree.setBackgroundEC(1e-6);
    octree.setIntegralRangeForMultiPoint(-600, 600, -600, 600, 0, 400);//x_min, x_max, y_min, y_max, z_min, z_max
    bool IsSymmetric=true;
    octree.runMultiPointSimulation(IsSymmetric, isEvalAdjoint);
    if(!runLoop){
        COMPLEX128_t *outPPM = new COMPLEX128_t[3*nPt*nFreqs];
        octree.getSimulationRes(Eigen::Map<Eigen::MatrixXcd> (outPPM, 3, nPt*nFreqs));
        Eigen::Map<Eigen::MatrixXcd> outFieldMat(outPPM, 3, nPt*nFreqs);
        std::cout<<"outPPM is:\n"<<outFieldMat.transpose()<<std::endl;
        delete[] outPPM;
    }
    octree.saveSimulationRes("E:/Documents/Auther_JintaiPhD/code/VFEM/tests/outs/obj001_multi_obsData.csv");

    std::cout << "========================================" << std::endl;
    std::cout << "========!!!   Quest Clear   !!!=========" << std::endl;
    std::cout << "========================================" << std::endl;
    delete[] multiTarget_Dir;
    delete[] multiSource_IsMagDipole;
    delete[] multiSource_Dir;
    delete[] multiSource_Loc;
    delete[] multiTarget_Loc;
    delete[] multi_momentForEachSource;
    delete[] multi_freqsForEachSource;
}



double sourceDiv_obj001_Jacobi(double x, double y, double z) {
    if (x>-30 &&x<30 && y>-30 &&y<30 && z>0 && z<10){
        return -1;
    }else{
        return 1;
    }
}
void test_Obj001_Jacobi(bool isNewPlan, bool runLoop, bool isEvalAdjoint) {
    double halfXYZ = 1.25*std::pow(2,10);
    vec3 halfSize(halfXYZ, halfXYZ, halfXYZ);
    vec3 center(0., 0., 0.);
    int64_t maxDepth=20;//6
    int64_t minDepth=4;
    OctreeVFEM octree(center, 1e-6, halfSize, maxDepth, minDepth);

    double rangeXYZ[6]={-160, 160, -20, 20, -5, 5};
    octree.subdivideWithMetralFunc((uint64_t)9,(uint64_t)9, 0.01, rangeXYZ, 6, groundRange);

    double rangeObj001[6]={-10, 10, -100, 100, 50, 125};
    octree.subdivideWithMetralFunc((uint64_t)9,(uint64_t)9, 1.0, rangeObj001, 6, obj001);

    double rangeSource[6]={-30, 30, -30, 30, 0, 10};
    octree.subdivideWithMetralFunc((uint64_t)9, (uint64_t)9, 1e-2, rangeSource, 6, sourceDiv_obj001_Jacobi);

    octree.subdivideByECcheck(1e-2, maxDepth, 2);
    octree.subdivideBalanced();
    //==========================================
    //矢量有限元计算测试
    //==========================================
    octree.setMetrialWithFunc(cellEC_obj001); 
    if (isNewPlan){
        octree.updateIndex();
    }else{
        octree.updateTotalLeafEdgeIndex();
    }
    char *outGrid = "E:/Documents/Auther_JintaiPhD/code/VFEM/tests/outs/testOctree.vtk";
    octree.toVTKFile(outGrid);
    std::cout<<"outGrid is:"<<outGrid<<std::endl;

    uint64_t nPt = 1;
    uint64_t nFreqs = 1;
    if (runLoop){
        nPt=31;
    }
    double *multiSource_Loc = new double[3*nPt]{0.0};
    double *multiSource_Dir = new double[3*nPt]{0.0};
    double *multiTarget_Loc = new double[3*nPt]{0.0};
    double *multiTarget_Dir = new double[3*nPt]{0.0};
    int *multiSource_IsMagDipole = new int[nPt]{1};

    for(uint64_t i=0; i<nPt; i++){
        multiSource_Loc[3*i+0] = 0.0;//x
        if (runLoop) multiSource_Loc[3*i+0] = -150.0+10*i;//x
        multiSource_Loc[3*i+1] = 0.0;//y
        multiSource_Loc[3*i+2] = -2.0;//z

        multiSource_Dir[3*i+0] = 0.0;//x
        multiSource_Dir[3*i+1] = 0.0;//y
        multiSource_Dir[3*i+2] = 1.0;//z

        multiTarget_Loc[3*i+0] = 2.0;//x
        if (runLoop) multiTarget_Loc[3*i+0] = -150.0+10*i+10.0;//x
        multiTarget_Loc[3*i+1] = 0.0;//y
        multiTarget_Loc[3*i+2] = -2.0;//z

        multiTarget_Dir[3*i+0] = 0.0;//x
        multiTarget_Dir[3*i+1] = 0.0;//y
        multiTarget_Dir[3*i+2] = 1.0;//z

        multiSource_IsMagDipole[i] = (int)true;
    }
    //==========================================
    octree.setMultiPointInfo(Eigen::Map<Eigen::MatrixXd> (multiSource_Loc, 3, nPt),
                        Eigen::Map<Eigen::MatrixXd> (multiSource_Dir, 3, nPt),
                        Eigen::Map<Eigen::MatrixXd> (multiTarget_Loc, 3, nPt),
                        Eigen::Map<Eigen::MatrixXd> (multiTarget_Dir, 3, nPt),
                        Eigen::Map<Eigen::MatrixXi> (multiSource_IsMagDipole, 1, nPt));
    
    double *multi_momentForEachSource = new double[nFreqs]{1.0};
    double *multi_freqsForEachSource = new double[nFreqs]{900.0};
    octree.setInfoForEachSource(Eigen::Map<Eigen::MatrixXd> (multi_momentForEachSource, 1, nFreqs),
                            Eigen::Map<Eigen::MatrixXd> (multi_freqsForEachSource, 1, nFreqs));
    octree.setBackgroundEC(1e-6);
    octree.setIntegralRangeForMultiPoint(-600, 600, -600, 600, 0, 400);//x_min, x_max, y_min, y_max, z_min, z_max
    bool IsSymmetric=true;
    octree.runMultiPointSimulation(IsSymmetric, isEvalAdjoint);
    COMPLEX128_t *outField = new COMPLEX128_t[3*nPt*nFreqs];
    octree.getSimulationRes(Eigen::Map<Eigen::MatrixXcd> (outField, 3, nPt*nFreqs));
    Eigen::Map<Eigen::MatrixXcd> outFieldMat(outField, 3, nPt*nFreqs);
    std::cout<<"outField is:\n"<<outFieldMat.transpose()<<std::endl;

    std::ofstream file("E:/Documents/Auther_JintaiPhD/code/VFEM/tests/outs/obj001_jacobi.csv");
    Eigen::MatrixXcd jacobi_;
    jacobi_.resize(3*nPt*nFreqs, octree.matJacobi_E.cols());
    jacobi_.block(0, 0, 1*nPt*nFreqs, octree.matJacobi_E.cols()) = octree.matJacobi_E;
    jacobi_.block(1*nPt*nFreqs, 0, 1*nPt*nFreqs, octree.matJacobi_E.cols()) = octree.matJacobi_L;
    Eigen::MatrixXcd imag_jacobiE, imag_jacobiL;
    imag_jacobiE = octree.matJacobi_E.imag();
    imag_jacobiL = octree.matJacobi_L.imag();
    jacobi_.block(2*nPt*nFreqs, 0, 1*nPt*nFreqs, octree.matJacobi_E.cols()) = imag_jacobiE.cwiseInverse().cwiseProduct(imag_jacobiL);
    file << jacobi_.transpose() << std::endl;
    file.close();

    std::cout << "========================================" << std::endl;
    std::cout << "========!!!   Quest Clear   !!!=========" << std::endl;
    std::cout << "========================================" << std::endl;
    delete[] multiTarget_Dir;
    delete[] multiSource_IsMagDipole;
    delete[] multiSource_Dir;
    delete[] multiSource_Loc;
    delete[] multiTarget_Loc;
    delete[] multi_momentForEachSource;
    delete[] multi_freqsForEachSource;
    delete[] outField;
}

double sourceDiv_obj_inv(double x, double y, double z) {
    if (x>-160 &&x<160 && y>-160 &&y<160 && z>-25 && z<-15){
        return -1;
    }else{
        return 1;
    }
}
void test_Obj001_multiPt_inversion(bool isNewPlan, bool runLoop, bool isEvalAdjoint) {
    double halfXYZ = 1.25*std::pow(2,10);
    vec3 halfSize(halfXYZ, halfXYZ, halfXYZ);
    vec3 center(0., 0., 0.);
    int64_t maxDepth=20;//6
    int64_t minDepth=4;
    OctreeVFEM octree(center, 1e-6, halfSize, maxDepth, minDepth);

    double rangeXYZ[6]={-160, 160, -20, 20, -5, 5};
    octree.subdivideWithMetralFunc((uint64_t)9,(uint64_t)9, 0.01, rangeXYZ, 6, groundRange);

    double rangeObj001[6]={-10, 10,-100,100, 50, 125};
    octree.subdivideWithMetralFunc((uint64_t)9,(uint64_t)9, 1.0, rangeObj001, 6, obj001);

    double rangeSource[6]={-160, 160, -160, 160, -25,-15};
    octree.subdivideWithMetralFunc((uint64_t)9,(uint64_t)9, 1e-6, rangeSource, 6, sourceDiv_obj_inv);

    octree.subdivideByECcheck(1e-2, maxDepth, 2);
    octree.subdivideBalanced();
    //==========================================
    //矢量有限元计算测试
    //==========================================
    octree.setMetrialWithFunc(cellEC_obj001); 
    if (isNewPlan){
        octree.updateIndex();
    }else{
        octree.updateTotalLeafEdgeIndex();
    }
    char *outGrid = "E:/Documents/Auther_JintaiPhD/code/VFEM/tests/outs/testOctree.vtk";
    octree.toVTKFile(outGrid);
    std::cout<<"outGrid is:"<<outGrid<<std::endl;

    uint64_t nPt = 1;
    uint64_t nFreqs = 1;
    if (runLoop){
        nPt=31*31;
        nFreqs=3;
    }
    double *multiSource_Loc = new double[3*nPt]{0.0};
    double *multiSource_Dir = new double[3*nPt]{0.0};
    double *multiTarget_Loc = new double[3*nPt]{0.0};
    double *multiTarget_Dir = new double[3*nPt]{0.0};
    int *multiSource_IsMagDipole = new int[nPt]{1};

    double x,y;
    for(uint64_t i=0; i<nPt; i++){
        y = ((int)(i/31))*10-150;
        x = ((int)(i%31))*10-150;

        multiSource_Loc[3*i+0] = 0.0;//x
        multiSource_Loc[3*i+1] = 0.0;//y
        multiSource_Loc[3*i+2] = -20.0;//z
        if (runLoop) multiSource_Loc[3*i+0] = x;//x
        if (runLoop) multiSource_Loc[3*i+1] = y;//y


        multiSource_Dir[3*i+0] = 0.0;//x
        multiSource_Dir[3*i+1] = 0.0;//y
        multiSource_Dir[3*i+2] = 1.0;//z

        multiTarget_Loc[3*i+0] = 10.0;//x
        multiTarget_Loc[3*i+1] = 0.0;//y
        multiTarget_Loc[3*i+2] = -20.0;//z
        if (runLoop) multiTarget_Loc[3*i+0] = x+10;//x
        if (runLoop) multiTarget_Loc[3*i+1] = y;//y

        multiTarget_Dir[3*i+0] = 0.0;//x
        multiTarget_Dir[3*i+1] = 0.0;//y
        multiTarget_Dir[3*i+2] = 1.0;//z
        multiSource_IsMagDipole[i] = (int)true;
    }
    // Eigen::Map<Eigen::MatrixXd> matSLoc(multiSource_Loc, 3, nPt);
    // std::cout<<"matSLoc is:\n"<<matSLoc.transpose()<<std::endl;
    //==========================================
    octree.setMultiPointInfo(Eigen::Map<Eigen::MatrixXd> (multiSource_Loc, 3, nPt),
                        Eigen::Map<Eigen::MatrixXd> (multiSource_Dir, 3, nPt),
                        Eigen::Map<Eigen::MatrixXd> (multiTarget_Loc, 3, nPt),
                        Eigen::Map<Eigen::MatrixXd> (multiTarget_Dir, 3, nPt),
                        Eigen::Map<Eigen::MatrixXi> (multiSource_IsMagDipole, 1, nPt));
    
    double *multi_momentForEachSource = new double[nFreqs]{1.0};
    double *multi_freqsForEachSource = new double[nFreqs]{900.0};
    if (runLoop){
        multi_freqsForEachSource[0] = 900.0;
        multi_freqsForEachSource[1] = 5000.0;
        multi_freqsForEachSource[2] = 10000.0;
        multi_momentForEachSource[0] = 1.0;
        multi_momentForEachSource[1] = 1.0;
        multi_momentForEachSource[2] = 1.0;
    }
    octree.setInfoForEachSource(Eigen::Map<Eigen::MatrixXd> (multi_momentForEachSource, 1, nFreqs),
                            Eigen::Map<Eigen::MatrixXd> (multi_freqsForEachSource, 1, nFreqs));
    octree.setBackgroundEC(1e-6);
    octree.setIntegralRangeForMultiPoint(-600, 600, -600, 600, 0, 400);//x_min, x_max, y_min, y_max, z_min, z_max
    bool IsSymmetric=true;
    octree.runMultiPointSimulation(IsSymmetric, isEvalAdjoint);
    if(!runLoop){
        COMPLEX128_t *outPPM = new COMPLEX128_t[3*nPt*nFreqs];
        octree.getSimulationRes(Eigen::Map<Eigen::MatrixXcd> (outPPM, 3, nPt*nFreqs));
        Eigen::Map<Eigen::MatrixXcd> outFieldMat(outPPM, 3, nPt*nFreqs);
        std::cout<<"outPPM is:\n"<<outFieldMat.transpose()<<std::endl;
        delete[] outPPM;
    }
    octree.saveSimulationRes("E:/Documents/Auther_JintaiPhD/code/VFEM/tests/outs/obj001_multi_obsData.csv");

    std::cout << "========================================" << std::endl;
    std::cout << "========!!!   Inversion   !!!=========" << std::endl;
    std::cout << "========================================" << std::endl;
    Eigen::MatrixXcd simulationHs(nPt*nFreqs, 1);
    Eigen::MatrixXcd XRef(octree.modelSize, 1);
    XRef.setOnes();
    XRef *= 1e-2;//背景电导率
    octree.getSimulationHs(Eigen::Map<Eigen::MatrixXcd>(simulationHs.data(), nPt*nFreqs,1), true);
    std::ofstream file("E:/Documents/Auther_JintaiPhD/code/VFEM/tests/outs/obj001_multi_obsData_onlyHsMatrix.csv");
    file << simulationHs << std::endl;
    file.close();
    octree.setObsData(simulationHs);
    octree.setRefModel(XRef);
    octree.setlambda(1.0, 1.0, 1.0, 1.0);
    Eigen::VectorXcd XReal(octree.modelSize, 1), XOut(octree.modelSize, 1);
    octree.getModel(XReal);
    octree.gaussNewtonInversion();
    octree.getModel(XOut);
    std::ofstream file2("E:/Documents/Auther_JintaiPhD/code/VFEM/tests/outs/obj001_multi_InvRes.csv");
    Eigen::MatrixXcd modelComp;
    modelComp.resize(octree.modelSize, 2);
    modelComp.block(0, 0, octree.modelSize, 1) = XReal;
    modelComp.block(0, 1, octree.modelSize, 1) = XOut;
    file2 << modelComp << std::endl;
    file2.close();
    std::cout << "========================================" << std::endl;
    std::cout << "========!!!   Quest Clear   !!!=========" << std::endl;
    std::cout << "========================================" << std::endl;
    delete[] multiTarget_Dir;
    delete[] multiSource_IsMagDipole;
    delete[] multiSource_Dir;
    delete[] multiSource_Loc;
    delete[] multiTarget_Loc;
    delete[] multi_momentForEachSource;
    delete[] multi_freqsForEachSource;
}



void test_VFEM(bool isNewPlan);
int main() {
    bool isNewPlan=true;
    bool runLOOP = false;
    bool isEvalAdjoint=false;
    // test_HalfSpace_new(isNewPlan,runLOOP);
    // test_Obj001(isNewPlan, runLOOP);
    // test_Obj001_multiPt(isNewPlan, false, false);
    test_Obj001_Jacobi(isNewPlan, false, true);
    // test_HalfSpace_multi(isNewPlan, true, isEvalAdjoint);
    // test_Obj001_multiPt_obsData(isNewPlan, true, isEvalAdjoint);
    test_gaussNewton();
    test_LBFGS();
    return 0;
}



void test_VFEM(bool isNewPlan){
    vec3 scale(1, 1, 1);
    vec3 halfSize(2*scale.x, 2*scale.y, 2*scale.z);
    vec3 center(0., 0., 0.);
    int64_t maxDepth=20;
    int64_t minDepth=1;
    OctreeVFEM octree(center, 1e-9, halfSize, maxDepth, minDepth);

    octree.root->childrenPtr[7]->subdivide(maxDepth,minDepth);
    octree.setMetrialWithFunc(cellEC_Halfspace);// Test case 3: Evaluate the electric field at a point
    // VFEM
    if(isNewPlan){
        octree.updateIndex();
    }else{
        octree.updateTotalLeafEdgeIndex();
    }
    PRINT_LINE_NUMBER();
    Eigen::SparseMatrix<double> modifiedMat;
    std::vector<BinEdge*> totalEdgesPtr;
    std::vector<uint64_t> MortonCodeSet;
    std::vector<OcTreeCell*> leafNodes;
    char dir[3] = {'X', 'Y', 'Z'};
    // OcTreeCell* aimCell = octree.root->childrenPtr[7]->childrenPtr[0];
    OcTreeCell* aimCell = octree.root->childrenPtr[4];
    if(isNewPlan){
        aimCell->getTransFromMat_new(modifiedMat, totalEdgesPtr);
    }else{
        aimCell->getTransFromMat(modifiedMat, totalEdgesPtr);
    }   
    std::cout<<modifiedMat<<std::endl;
    for (int i = 0; i < totalEdgesPtr.size(); i++) {
        printf("dir: %c, len:%4.1f, index:%4d, ", dir[totalEdgesPtr[i]->getDirection()], totalEdgesPtr[i]->getLength(), totalEdgesPtr[i]->index);
        totalEdgesPtr[i]->print();
    }

#if true
    octree.root->getLeafNodes(MortonCodeSet, leafNodes);
    std::vector<double> freqs;
    freqs.push_back(10000);
    bool isMagDipoleSource=true;
    bool evalMagField=false;
    double magMoment=1.0;
    octree.setSource(
        Eigen::Vector3d(0, 0, -30),
        Eigen::Vector3d(0, 0, 1),
        magMoment, isMagDipoleSource, freqs);
    COMPLEX128_t backgroudEC=1e-9;
    octree.setBackgroundEC(backgroudEC);
    bool IsSymmetric=true;
    if(isNewPlan){
        octree.checkConstrain();
        octree.evalSystemPrimaryField_MagSource(evalMagField);
        octree.assembleSystemMatrx_new(IsSymmetric);
        octree.solveWithMUMPS(IsSymmetric, true);
    }else{
        octree.checkConstrain();
        octree.evalSystemPrimaryField_MagSource(evalMagField);
        octree.assembleSystemMatrx(IsSymmetric);
        octree.solveWithMUMPS(IsSymmetric, true);
    }  
    // double underGroundTarget[3] = {7.5, 1.0, 30};
    double underGroundTarget[3] = {0.5, 0.5, 0.5};
    double airTarget[3] = {10, 0, -30};
    COMPLEX128_t outField[3];
    octree.eval_Ep(underGroundTarget,3, outField,3);
    std::cout << "========================================" << std::endl;
    std::cout << "==========!!  Source Info  !!===========" << std::endl;
    std::cout << "========================================" << std::endl;
    printf("sourceLoc: (%.1f, %.1f, %.1f)\n", octree.sourceDipoleLoc[0], octree.sourceDipoleLoc[1], octree.sourceDipoleLoc[2]);
    printf("sourceDir: (%.1f, %.1f, %.1f)\n", octree.sourceDipoleDir[0], octree.sourceDipoleDir[1], octree.sourceDipoleDir[2]);
    printf("sourceMag: %.1f, frequency:%.1f\n", octree.magMoment, octree.sourceFreqs.back());

    
    std::cout << "========================================" << std::endl;
    std::cout << "====!!  Underground Target Test  !!=====" << std::endl;
    std::cout << "========================================" << std::endl;
    printf("underGroundTarget: (%.1f, %.1f, %.1f)\n", underGroundTarget[0], underGroundTarget[1], underGroundTarget[2]);
    std::cout<<"outField Ep:"<<Eigen::Vector3cd(outField[0], outField[1], outField[2]).transpose()<<std::endl;
    if(isNewPlan){
        octree.eval_Es_new(underGroundTarget,3, outField,3);
    }else{
        octree.eval_Es(underGroundTarget,3, outField,3);
    }  
    std::cout<<"outField Es:"<<Eigen::Vector3cd(outField[0], outField[1], outField[2]).transpose()<<std::endl;
#endif

#if false
    std::cout << "========================================" << std::endl;
    std::cout << "=====!!!!   Air Target Test   !!!!======" << std::endl;
    std::cout << "========================================" << std::endl;
    double integralZone[6] = {-200, 200, -200, 200, 0, 200};
    if(isNewPlan){
        octree.eval_Hs_integral_new(airTarget,3, outField,3,
                            integralZone[0],integralZone[1],integralZone[2],integralZone[3],integralZone[4],integralZone[5]);
    }else{
        octree.eval_Hs_integral(airTarget,3, outField,3,
                            integralZone[0],integralZone[1],integralZone[2],integralZone[3],integralZone[4],integralZone[5]);
    }
    printf("airTarget: (%.1f, %.1f, %.1f)\n", airTarget[0], airTarget[1], airTarget[2]);
    printf("integral Zone: (%.1f~%.1f,%.1f~%.1f, %.1f~%.1f)\n",
    integralZone[0],integralZone[1],integralZone[2],integralZone[3],integralZone[4],integralZone[5]);
    std::cout<<"outField Hs:"<<Eigen::Vector3cd(outField[0], outField[1], outField[2]).transpose()<<std::endl;
    // std::cout<<36*octree.matSystem->toDense().real()<<std::endl;
    // std::cout<<"determinant():"<<octree.matSystem->toDense().determinant()<<std::endl;
#endif
    std::cout << "========================================" << std::endl;
    std::cout << "========!!!   Quest Clear   !!!=========" << std::endl;
    std::cout << "========================================" << std::endl;
}