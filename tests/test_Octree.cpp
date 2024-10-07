#include <iostream>
#include <fstream>
#include <cassert>
#include <cmath>
#include "E:\\Documents\\Auther_JintaiPhD\\code\\VFEM\\src\\Octree.cpp"
#define GroundXYrange 140

void testMap(Eigen::Map<Eigen::Matrix2d> matA, int x) {
    matA(0,0)=x;
}
COMPLEX128_t cellEC_Halfspace(double x, double y, double z) {
    if (z<0)
    {   return 1e-9;
    }else{return 0.01;
    }
}
double groundRange(double x, double y, double z) {
    double R = std::sqrt(x*x+y*y);
    if (R<GroundXYrange && z>-6 && z<6){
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
    if (R<50 && z>-6 && z<50){
        return -1;
    }else{
        return 1;
    }
}

double gR_halfspace003(double x, double y, double z) {
    double R = std::sqrt(x*x+y*y);
    if (R<50 && z>0 && z<5){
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
void test_HalfSpace(){
    double halfXYZ = 1.25*std::pow(2,10);
    vec3 halfSize(halfXYZ, halfXYZ, halfXYZ);
    vec3 center(0., 0., 0.);
    int64_t maxDepth=20;//6
    int64_t minDepth=5;
    OctreeVFEM octree(center, 1e-9, halfSize, maxDepth, minDepth);


    octree.subdivideBalanced();
    double rangeXYZ[6]={-100, 100, -100, 100, -10, 100};
    octree.subdivideWithMetralFunc((uint64_t)9, 0.01, rangeXYZ, 6, gR_halfspace001);
    double rangeXYZ2[6]={-50, 50, -50, 50, 0, 50};
    octree.subdivideWithMetralFunc((uint64_t)10, 0.01, rangeXYZ2, 6, gR_halfspace002);
    double rangeXYZ3[6]={-50, 50, -50, 50, 0, 5};
    octree.subdivideWithMetralFunc((uint64_t)11, 0.01, rangeXYZ3, 6, gR_halfspace003);
    octree.subdivideByECcheck(1e-2, maxDepth, 2);
    octree.subdivideBalanced();
    octree.setMetrialWithFunc(cellEC_Halfspace);// Test case 3: Evaluate the electric field at a point

    //==========================================
    //矢量有限元计算测试
    //==========================================
    octree.setMetrialWithFunc(cellEC_Halfspace); 
    // VFEM
    octree.updateTotalLeafEdgeIndex();
    char *outGrid = "E:/Documents/Auther_JintaiPhD/code/VFEM/tests/outs/testOctree.vtk";
    octree.toVTKFile(outGrid);
    std::cout<<"outGrid is:"<<outGrid<<std::endl;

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
    
    octree.applyBoundaryCondition();
    
    octree.evalSystemPrimaryField_MagSource(evalMagField);
    
    bool IsSymmetric=true;
    octree.assembleSystemMatrx(IsSymmetric);
    
    octree.solveWithMUMPS(IsSymmetric, true);
    
    double underGroundTarget[3] = {7.5, 1.0, 30};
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
    octree.eval_Es(underGroundTarget,3, outField,3);
    std::cout<<"outField Es:"<<Eigen::Vector3cd(outField[0], outField[1], outField[2]).transpose()<<std::endl;
    std::cout<<"地下  cyFEM二次场Ex: (9.41255086050923e-09-5.6775019890375736e-09j)\n地下  cyFEM二次场Ey: (-7.047592599924257e-08+4.254859923264036e-08j)\n地下  cyFEM二次场Ez: (-1.9304165796219603e-14+1.367617512062613e-13j)"<<std::endl;

    std::cout << "========================================" << std::endl;
    std::cout << "=====!!!!   Air Target Test   !!!!======" << std::endl;
    std::cout << "========================================" << std::endl;
    double integralZone[6] = {-300, 300, -300, 300, 0, 300};

    octree.eval_Hs_integral(airTarget,3, outField,3,
                            integralZone[0],integralZone[1],integralZone[2],integralZone[3],integralZone[4],integralZone[5]);
    printf("airTarget: (%.1f, %.1f, %.1f)\n", airTarget[0], airTarget[1], airTarget[2]);
    printf("integral Zone: (%.1f~%.1f,%.1f~%.1f, %.1f~%.1f)\n",
    integralZone[0],integralZone[1],integralZone[2],integralZone[3],integralZone[4],integralZone[5]);
    std::cout<<"outField Hs:"<<Eigen::Vector3cd(outField[0], outField[1], outField[2]).transpose()<<std::endl;
    std::cout<<"目标点empymod二次场Hz: (-5.988641930467777e-08-8.829106081853979e-08j)\n目标点  cyFEM二次场Hz: (-5.6664215574510945e-08-8.71693863458717e-08j)"<<std::endl;
    octree.eval_PPM(airTarget,3, outField,3, integralZone[0],integralZone[1],integralZone[2],integralZone[3],integralZone[4],integralZone[5]);
    std::cout<<"outPPM:"<<Eigen::Vector3cd(outField[0], outField[1], outField[2]).transpose()<<std::endl;
    std::cout << "========================================" << std::endl;
    std::cout << "========!!!   Quest Clear   !!!=========" << std::endl;
    std::cout << "========================================" << std::endl;
}


void test_Obj001() {
    double halfXYZ = 1.25*std::pow(2,10);
    vec3 halfSize(halfXYZ, halfXYZ, halfXYZ);
    vec3 center(0., 0., 0.);
    int64_t maxDepth=20;//6
    int64_t minDepth=4;
    OctreeVFEM octree(center, 1e-9, halfSize, maxDepth, minDepth);

    double rangeXYZ[6]={-GroundXYrange, GroundXYrange, -GroundXYrange, GroundXYrange, -4, 4};
    octree.subdivideWithMetralFunc((uint64_t)10, 0.01, rangeXYZ, 6, groundRange);
    double rangeObj001[6]={-10,10,-100,100,50,125};
    octree.subdivideWithMetralFunc((uint64_t)9, 1.0, rangeObj001, 6, obj001);

    octree.subdivideByECcheck(1e-2, maxDepth, 2);
    octree.subdivideBalanced();
    //==========================================
    //矢量有限元计算测试
    //==========================================
    // octree.setMetrialWithFunc(cellEC_Halfspace); 
    octree.updateTotalLeafEdgeIndex();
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
    COMPLEX128_t backgroudEC=1e-9;
    octree.setBackgroundEC(backgroudEC);
    octree.applyBoundaryCondition();
    octree.evalSystemPrimaryField_MagSource(evalMagField);
    bool IsSymmetric=true;
    octree.assembleSystemMatrx(IsSymmetric);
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
    double integralZone[6] = {-300, 300, -300, 300, 0, 300};
    octree.eval_Hs_integral(airTarget,3, outField,3, integralZone[0],integralZone[1],integralZone[2],integralZone[3],integralZone[4],integralZone[5]);
    printf("airTarget: (%.1f, %.1f, %.1f)\n", airTarget[0], airTarget[1], airTarget[2]);
    printf("integral Zone: (%.1f~%.1f,%.1f~%.1f, %.1f~%.1f)\n",
    integralZone[0],integralZone[1],integralZone[2],integralZone[3],integralZone[4],integralZone[5]);
    std::cout<<"outField Hs:"<<Eigen::Vector3cd(outField[0], outField[1], outField[2]).transpose()<<std::endl;

    octree.eval_PPM(airTarget,3, outField,3, integralZone[0],integralZone[1],integralZone[2],integralZone[3],integralZone[4],integralZone[5]);
    std::cout<<"outPPM:"<<Eigen::Vector3cd(outField[0], outField[1], outField[2]).transpose()<<std::endl;
    
    //out to .csv
    FILE* fp = fopen("E:/Documents/Auther_JintaiPhD/code/VFEM/tests/outs/obj001.csv", "w");
    fprintf(fp, "x,real(Hz)(ppm),imag(Hz)(ppm)\n");
    double xLoc = -100.0;
    for(int i=0; i<21; i++){
        octree.setSource(
        Eigen::Vector3d(xLoc+i*10.0, 0, -20),Eigen::Vector3d(0, 0, 1),magMoment, isMagDipoleSource, freqs);
        octree.applyBoundaryCondition();
        octree.evalSystemPrimaryField_MagSource(evalMagField);
        octree.assembleSystemMatrx(IsSymmetric);
        octree.solveWithMUMPS(IsSymmetric, false);
        airTarget[0] = xLoc+i*10.0 +10;
        integralZone[0] = -100+xLoc+i*10.0;
        integralZone[1] = 100+xLoc+i*10.0;
        octree.eval_PPM(airTarget, 3, outField,3,
                        integralZone[0],integralZone[1],
                        integralZone[2],integralZone[3],
                        integralZone[4],integralZone[5]);
        fprintf(fp, "%5.1f, %8.2f, %8.2f\n", xLoc+i*10.0+5.0, outField[2].real(), outField[2].imag());
        printf("PPM: %5.1f, %8.2f, %8.2f\n", xLoc+i*10.0+5.0, outField[2].real(), outField[2].imag());
    }
    fclose(fp);
    std::cout << "========================================" << std::endl;
    std::cout << "========!!!   Quest Clear   !!!=========" << std::endl;
    std::cout << "========================================" << std::endl;
}

void testEigen(){
    Eigen::Matrix<COMPLEX128_t,3,3> matA;
    uint64_t size = 3;
    matA<<1,2,3,
        2,1,3,
        3,3,1;
    std::cout<<matA<<std::endl;
    Eigen::SparseMatrix<COMPLEX128_t> sysMatTemp = matA.sparseView();
    Eigen::SparseMatrix<COMPLEX128_t> sysMat = sysMatTemp.triangularView<Eigen::Upper>();
    std::cout<<sysMat<<std::endl;
    COMPLEX128_t outField[3];
    COMPLEX128_t rhs[3]={14,13,12};
    MUMPSEigen3(Eigen::Map<Eigen::SparseMatrix<COMPLEX128_t>>(
            sysMat.rows(),sysMat.cols(), 
            sysMat.nonZeros(), sysMat.outerIndexPtr(), sysMat.innerIndexPtr(), sysMat.valuePtr()),
            Eigen::Map<Eigen::VectorXcd>(outField, size),
            Eigen::Map<Eigen::VectorXcd>(rhs, size),
            true,                                                                                
            true);
    //1,2,3 output
    std::cout<<"out"<<outField[0]<<", "<<outField[1]<<", "<<outField[2]<<std::endl;
}

void test_VFEM(){
    vec3 scale(1, 1, 1);
    vec3 halfSize(2*scale.x, 2*scale.y, 2*scale.z);
    vec3 center(0., 0., 0.);
    int64_t maxDepth=20;
    int64_t minDepth=2;
    OctreeVFEM octree(center, 1e-9, halfSize, maxDepth, minDepth);

    // octree.root->childrenPtr[0]->subdivide(maxDepth,minDepth);
    Eigen::SparseMatrix<double> modifiedMat;
    std::vector<BinEdge*> totalEdgesPtr;
    std::vector<uint64_t> MortonCodeSet;
    std::vector<OcTreeCell*> leafNodes;
    char dir[3] = {'X', 'Y', 'Z'};
    // octree.root->childrenPtr[4]->childrenPtr[4]->subdivide(maxDepth,minDepth);
    octree.setMetrialWithFunc(cellEC_Halfspace);// Test case 3: Evaluate the electric field at a point
    // VFEM
    octree.updateTotalLeafEdgeIndex();
    #if true
    octree.root->getLeafNodes(MortonCodeSet, leafNodes);
    PRINT_LINE_NUMBER();

    std::vector<double> freqs;
    freqs.push_back(10000);
    bool isMagDipoleSource=true;
    bool evalMagField=false;
    double magMoment=1.0;
    PRINT_LINE_NUMBER();
    octree.setSource(
        Eigen::Vector3d(0, 0, -30),
        Eigen::Vector3d(0, 0, 1),
        magMoment, isMagDipoleSource, freqs);
    COMPLEX128_t backgroudEC=1e-9;
    octree.setBackgroundEC(backgroudEC);
    PRINT_LINE_NUMBER();
    octree.applyBoundaryCondition();
    PRINT_LINE_NUMBER();
    octree.evalSystemPrimaryField_MagSource(evalMagField);
    PRINT_LINE_NUMBER();
    bool IsSymmetric=true;
    octree.assembleSystemMatrx(IsSymmetric);
    PRINT_LINE_NUMBER();
    octree.solveWithMUMPS(IsSymmetric, true);
    PRINT_LINE_NUMBER();
    // double underGroundTarget[3] = {7.5, 1.0, 30};
    double underGroundTarget[3] = {0.5, 0.5, 0.5};
    double airTarget[3] = {10, 0, -30};
    COMPLEX128_t outField[3];
    octree.eval_Ep(underGroundTarget,3, outField,3);
    PRINT_LINE_NUMBER();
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
    octree.eval_Es(underGroundTarget,3, outField,3);
    std::cout<<"outField Es:"<<Eigen::Vector3cd(outField[0], outField[1], outField[2]).transpose()<<std::endl;

    std::cout << "========================================" << std::endl;
    std::cout << "=====!!!!   Air Target Test   !!!!======" << std::endl;
    std::cout << "========================================" << std::endl;
    double integralZone[6] = {-200, 200, -200, 200, 0, 200};

    octree.eval_Hs_integral(airTarget,3, outField,3,
                            integralZone[0],integralZone[1],integralZone[2],integralZone[3],integralZone[4],integralZone[5]);
    printf("airTarget: (%.1f, %.1f, %.1f)\n", airTarget[0], airTarget[1], airTarget[2]);
    printf("integral Zone: (%.1f~%.1f,%.1f~%.1f, %.1f~%.1f)\n",
    integralZone[0],integralZone[1],integralZone[2],integralZone[3],integralZone[4],integralZone[5]);
    std::cout<<"outField Hs:"<<Eigen::Vector3cd(outField[0], outField[1], outField[2]).transpose()<<std::endl;
    #endif
    // std::cout<<36*octree.matSystem->toDense().real()<<std::endl;
    // std::cout<<"determinant():"<<octree.matSystem->toDense().determinant()<<std::endl;
    std::cout << "========================================" << std::endl;
    std::cout << "========!!!   Quest Clear   !!!=========" << std::endl;
    std::cout << "========================================" << std::endl;
}


int main() {
    // testEigen();
    test_HalfSpace();
    // test_Obj001();
    // test_VFEM();
    return 0;
}
