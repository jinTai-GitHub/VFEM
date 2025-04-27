#include <iostream>
#include <fstream>
#include <cassert>
#include <cmath>
#include "../src/Octree.cpp"
#include "../src/OctreeVFEMmpi.cpp"
#include "test_inversion.hpp"
#include "./data/geoFieldMod.h" //加载地形的多项式函数
#include "../src/SMWpp.h"
double groundRange(double x, double y, double z) {
    double R = std::sqrt(x*x+y*y);
    if (R<120 && z>0 && z<6){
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

double sourceDiv_obj001(double x, double y, double z) {
    if (x>-160 &&x<160 && y>-20 &&y<20 && z>-25 && z<-15){
        return -1;
    }else{
        return 1;
    }
}

COMPLEX128_t cellEC_obj001(double x, double y, double z) {
    if(x>-10 && x<10 && y>-100 && y<100 && z>50 && z<125)
    {   
        return 0.01;
    }else if(z>0){
        return 0.01;
    }else{
        return 1e-6;
    }
}

void makeOctree_beautiful(OctreeVFEMmpi &octree){
    std::string dataFile = "./data/polys.txt";
    std::vector<std::vector<Pointp2d>> polygons;
    readPolyons(dataFile, polygons);
    double rangeTerrin[6]={-2900, 2900, -50, 50, -1000, 2000};
    double rangeFly[6]={-1500, 1500, -50, 50, -1000, 2000};
    auto funTerrin = [polygons](double x, double y, double z)->double{
        Pointp2d testPoint{x,z};
        if (pointInPolygon(testPoint, polygons[0]))return -1.0;
        return 1.0;
    };
    auto funFlyLine = [polygons](double x, double y, double z)->double{
        Pointp2d testPoint{x,z+200};
        if (pointInPolygon(testPoint, polygons[0]))return -1.0;
        return 1.0;
    };
    auto funcECALL = [polygons](double x, double y, double z)->double{
        Pointp2d testPoint{x,z};
        if (not pointInPolygon(testPoint, polygons[0])) return 1e-6;
        if (pointInPolygon(testPoint, polygons[9]) || pointInPolygon(testPoint, polygons[11]) || pointInPolygon(testPoint, polygons[13])  || pointInPolygon(testPoint, polygons[14]) || pointInPolygon(testPoint, polygons[10])|| pointInPolygon(testPoint, polygons[12])) return 0.1; //Fe
        if (pointInPolygon(testPoint, polygons[15]) || pointInPolygon(testPoint, polygons[16])) return 0.2; //Cu
        if (pointInPolygon(testPoint, polygons[1]) || pointInPolygon(testPoint, polygons[17]) || pointInPolygon(testPoint, polygons[18])) return 0.005; //green
        if (pointInPolygon(testPoint, polygons[2])) return 0.002;
        if (pointInPolygon(testPoint, polygons[3])) return 0.01;
        if (pointInPolygon(testPoint, polygons[4])) return 0.02;
        if (pointInPolygon(testPoint, polygons[5])) return 0.04;
        if (pointInPolygon(testPoint, polygons[6])) return 0.002;
        if (pointInPolygon(testPoint, polygons[7])) return 0.015;
        if (pointInPolygon(testPoint, polygons[8])) return 0.003;
        return 0.01;
    };

    octree.subdivideWithMetralFunc((uint64_t)10,(uint64_t)13, 0.01, rangeTerrin, 6, funTerrin);
    octree.subdivideBalanced();
    octree.subdivideWithMetralFunc((uint64_t)10,(uint64_t)12, 1e-6, rangeFly, 6, funFlyLine);

    int divIDs[]={2,4,6,8};
    for(int idLayer = 0; idLayer<4; idLayer++){
        auto layerFunc = [polygons,idLayer,divIDs](double x, double y, double z)->double{
            Pointp2d testPoint{x,z};
            if (pointInPolygon(testPoint, polygons[divIDs[idLayer]]))return -1.0;
            return 1.0;};
        octree.subdivideWithMetralFunc((uint64_t)9,(uint64_t)10, 0.01, rangeTerrin, 6, layerFunc);
    }
    octree.subdivideBalanced();
    int divIDs2[]={9, 11, 13, 14,15, 16, 17, 18, 10,12}; //Fe-0-3, Cu4-5 //这些矿脉很窄，处理的时候多做平衡八叉树检查
    for (int idLoop = 0; idLoop<3; idLoop++){
        for(int idLayer = 0; idLayer<10; idLayer++){
            auto layerFunc = [polygons,idLayer,divIDs2](double x, double y, double z)->double{
                Pointp2d testPoint{x,z};
                if (pointInPolygon(testPoint, polygons[divIDs2[idLayer]]))return -1.0;
                return 1.0;};
            octree.subdivideWithMetralFunc((uint64_t)9,(uint64_t)11, 0.6, rangeTerrin, 6, layerFunc);
            octree.subdivideBalanced();
        }   
        octree.subdivideBalanced();
    }
    int64_t maxDepth=20, minDepth=4;
    double ECtolerence = 1e-2;
    octree.subdivideByECcheck(ECtolerence, maxDepth, minDepth);
    octree.subdivideBalanced();
    octree.setMetrialWithFunc(funcECALL); 
    octree.updateIndex();
}

void makeOctree_beautiful_fault(OctreeVFEMmpi &octree){
    double halfXYZ = 1.25*std::pow(2,10);
    vec3 halfSize(halfXYZ, halfXYZ, halfXYZ);
    vec3 center(0., 0., 0.);
    int64_t maxDepth=20;//6
    int64_t minDepth=4;
    double rangeXYZ[6]={-160, 160, -20, 20, -5, 5};
    double rangeTerrin[6]={-1000, 1000, -1000, 1000, -300, 400};
    double rangeFunFlyLine[6]={-300, 300, -100, 100, -300, 400};
    double rangefunFault[6]={-1000, 1000, -300, 300, -500, 2000};

    auto funTerrin = [](double x,double y,double z)->double{
        double r = std::sqrt(x*x+y*y);
        double ground = -100*std::cos(x/500*y/500*2*M_PI)*std::exp(-1.0*(r/100.0)*(r/100.0));
        if (z>ground) return -1.0;
        return 1.0;
    };

    auto funFlyLine = [](double x,double y,double z)->double{
        double r = std::sqrt(x*x+y*y);
        double ground = -100*std::cos(x/500*y/500*2*M_PI)*std::exp(-1.0*(r/100.0)*(r/100.0))-100;
        if (z>ground) return -1.0;
        return 1.0;
    };

    auto funFault=[](double x,double y,double z)->double{
        double r = std::sqrt(x*x+y*y);
        double ground = -100*std::cos(x/500*y/500*2*M_PI)*std::exp(-1.0*(r/100.0)*(r/100.0));
        if ((z>(2*x+300)) && (z<(2*x+400)) && z>ground) return -1.0;
        return 1.0;
    };

    auto funcECALL=[](double x,double y,double z)->double{
        double r = std::sqrt(x*x+y*y);
        double ground = -100*std::cos(x/500*y/500*2*M_PI)*std::exp(-1.0*(r/100.0)*(r/100.0));
        if ((z>(2*x+300)) && (z<(2*x+400)) && z>ground) return 0.1;
        // if (x>0 && z>0 && z<ground) return 1.0;
        if (z>ground) return 0.01;
        return 1e-6;
    };

    octree.subdivideWithMetralFunc((uint64_t)10,(uint64_t)11, 0.01, rangeTerrin, 6, funTerrin);
    octree.subdivideWithMetralFunc((uint64_t)10,(uint64_t)11, 1e-6, rangeFunFlyLine, 6, funFlyLine);
    octree.subdivideWithMetralFunc((uint64_t)9,(uint64_t)11, 1.0, rangefunFault, 6, funFault);

    octree.subdivideByECcheck(1e-2, maxDepth, 2);
    octree.subdivideBalanced();
    octree.setMetrialWithFunc(funcECALL); 
    octree.updateIndex();
}

void makeOctree_obj001_1W7(OctreeVFEMmpi &octree){
    // double halfXYZ = 1.25*std::pow(2,10);
    // vec3 halfSize(halfXYZ, halfXYZ, halfXYZ);
    vec3 center(0., 0., 0.);
    int64_t maxDepth=20;//6
    int64_t minDepth=4;
    double rangeXYZ[6]={-160, 160, -20, 20, -5, 5};
    auto funSource = [](double x,double y,double z)->double{
        if (std::sqrt(x*x+y*y)<120 && z>0 && z<6) return -1.0;
        return 1.0;};
    octree.subdivideWithMetralFunc((uint64_t)9,(uint64_t)9, 0.01, rangeXYZ, 6, funSource);
    double rangeObj001[6]={-10, 10,-100,100, 50, 125};
    octree.subdivideWithMetralFunc((uint64_t)9,(uint64_t)9, 0.01, rangeObj001, 6, obj001);

    octree.subdivideByECcheck(1e-2, maxDepth, 2);
    octree.subdivideBalanced();
    octree.setMetrialWithFunc(cellEC_obj001); 
    octree.updateIndex();
}

void makeOctree_obj001_2W6(OctreeVFEMmpi &octree){
    double halfXYZ = 1.25*std::pow(2,10);
    vec3 halfSize(halfXYZ, halfXYZ, halfXYZ);
    vec3 center(0., 0., 0.);
    int64_t maxDepth=20;//6
    int64_t minDepth=4;
    double rangeXYZ[6]={-120, 120, -120, 120, -5, 5};
    auto funSource = [](double x,double y,double z)->double{
        if (std::sqrt(x*x+y*y)<120 && z>0 && z<5) return -1.0;
        return 1.0;};
    octree.subdivideWithMetralFunc((uint64_t)9,(uint64_t)9, 0.01, rangeXYZ, 6, funSource);
    double rangeObj001[6]={-10, 10,-100,100, 50, 125};
    octree.subdivideWithMetralFunc((uint64_t)9,(uint64_t)9, 1.0, rangeObj001, 6, obj001);
    octree.subdivideByECcheck(1e-2, maxDepth, 2);
    octree.subdivideBalanced();
    octree.setMetrialWithFunc(cellEC_obj001); 
    octree.updateIndex();
}

void makeOctree_obj002_inv(OctreeVFEMmpi &octree){
    double rangeXYZ[6]={-360, 360, -360, 360, -50, 50};//注意对称一下 funSource用到了
    double rangeObj001[6]={-50, 0, -50, 50, 50, 100};
    double rangeObj002[6]={-50, 50, -50, 50, 50, 100};
    double rangeSource[6]={-320, 320, -320, 320, -100, 0};

    auto funGround = [&rangeXYZ](double x,double y,double z)->double{
        // if (std::sqrt(x*x+y*y)<std::sqrt(rangeXYZ[0]*rangeXYZ[0]+rangeXYZ[2]*rangeXYZ[2]) && z>0 && z<5) return -1.0;
        if (z>-5 && z<5) return -1.0;
        return 1.0;};
    auto funObj001 = [&rangeObj001](double x,double y,double z)->double{
        if(x>rangeObj001[0] && x<rangeObj001[1]  && y>rangeObj001[2]  && y<rangeObj001[3]  && z>rangeObj001[4]  && z<rangeObj001[5] ) return -1.0;
        return 1.0;};
    auto funObj002 = [&rangeObj002](double x,double y,double z)->double{
        if(x>rangeObj002[0] && x<rangeObj002[1]  && y>rangeObj002[2]  && y<rangeObj002[3]  && z>rangeObj002[4]  && z<rangeObj002[5] ) return -1.0;
        return 1.0;};

    auto funSource = [&rangeXYZ](double x,double y,double z)->double{
        if (z>-25 && z<-15) return -1.0;
        return 1.0;};

    octree.subdivideWithMetralFunc((uint64_t)8,(uint64_t)8, 0.01, rangeXYZ, 6, funGround);
    octree.subdivideWithMetralFunc((uint64_t)8,(uint64_t)8, 1e-6, rangeSource, 6, funSource);
    // octree.subdivideWithMetralFunc((uint64_t)9,(uint64_t)9, 0.005, rangeObj001, 6, funObj001);
    octree.subdivideWithMetralFunc((uint64_t)9,(uint64_t)9, 0.1, rangeObj002, 6, funObj002);

    int64_t maxDepth=20; int64_t minDepth=4;
    octree.subdivideByECcheck(1e-2, maxDepth, minDepth);
    octree.subdivideBalanced();
    auto funObj002_cellsEC = [&rangeObj001, &rangeObj002](double x,double y,double z)->double{
        if(x>rangeObj002[0] && x<rangeObj002[1]  && y>rangeObj002[2]  && y<rangeObj002[3]  && z>rangeObj002[4]  && z<rangeObj002[5]){
            return 0.1;
        }else if(x>rangeObj001[0] && x<rangeObj001[1]  && y>rangeObj001[2]  && y<rangeObj001[3]  && z>rangeObj001[4]  && z<rangeObj001[5])
        {   
            return 0.1;
        }else if(z>0){
            return 0.01;
        }else{
            return 1e-6;
        }
    };
    octree.setMetrialWithFunc(funObj002_cellsEC); 
    octree.updateIndex();
}

void makeOctree_obj002_homogenious_inv(OctreeVFEMmpi &octree){
    double rangeXYZ[6]={-360, 360, -360, 360, -50, 50};//注意对称一下 funSource用到了
    double rangeObj001[6]={-30, 30, -30, 30, 50, 100};
    double rangeObj002[6]={-50, 50, -50, 50, 0, 30};
    double rangeSource[6]={-320, 320, -320, 320, -100, 0};

    auto funGround = [&rangeXYZ](double x,double y,double z)->double{
        // if (std::sqrt(x*x+y*y)<std::sqrt(rangeXYZ[0]*rangeXYZ[0]+rangeXYZ[2]*rangeXYZ[2]) && z>0 && z<5) return -1.0;
        if (z>-5 && z<5) return -1.0;
        return 1.0;};
    auto funObj001 = [&rangeObj001](double x,double y,double z)->double{
        if(x>rangeObj001[0] && x<rangeObj001[1]  && y>rangeObj001[2]  && y<rangeObj001[3]  && z>rangeObj001[4]  && z<rangeObj001[5] ) return -1.0;
        return 1.0;};
    auto funObj002 = [&rangeObj002](double x,double y,double z)->double{
        if(x>rangeObj002[0] && x<rangeObj002[1]  && y>rangeObj002[2]  && y<rangeObj002[3]  && z>rangeObj002[4]  && z<rangeObj002[5] ) return -1.0;
        return 1.0;};

    auto funSource = [&rangeXYZ](double x,double y,double z)->double{
        if (z>-25 && z<-15) return -1.0;
        return 1.0;};

    octree.subdivideWithMetralFunc((uint64_t)7,(uint64_t)7, 0.01, rangeXYZ, 6, funGround);
    octree.subdivideWithMetralFunc((uint64_t)8,(uint64_t)8, 1e-6, rangeSource, 6, funSource);
    // octree.subdivideWithMetralFunc((uint64_t)9,(uint64_t)9, 0.1, rangeObj001, 6, funObj001);
    int innerDepth = 9;
    octree.subdivideWithMetralFunc((uint64_t)8,(uint64_t)8, 0.1, rangeObj002, 6, funObj002, innerDepth);

    int64_t maxDepth=20; int64_t minDepth=4;
    octree.subdivideByECcheck(1e-2, maxDepth, minDepth);
    octree.subdivideBalanced();
    auto funObj002_cellsEC = [&rangeObj001, &rangeObj002](double x,double y,double z)->double{
        if(x>rangeObj002[0] && x<rangeObj002[1]  && y>rangeObj002[2]  && y<rangeObj002[3]  && z>rangeObj002[4]  && z<rangeObj002[5]){
            return 0.1;
        }else if(z>0){
            return 0.01;
        }else{
            return 0.01;
        }
    };
    octree.setMetrialWithFunc(funObj002_cellsEC); 
    octree.updateIndex();
}


void makeOctree_obj002_homogenious(OctreeVFEMmpi &octree){
    double rangeXYZ[6]={-360, 360, -360, 360, -50, 50};//注意对称一下 funSource用到了
    double rangeObj001[6]={-30, 30, -30, 30, 50, 100};
    double rangeObj002[6]={-30, 30, -30, 30, 50, 100};
    double rangeSource[6]={-320, 320, -320, 320, -100, 0};

    auto funGround = [&rangeXYZ](double x,double y,double z)->double{
        // if (std::sqrt(x*x+y*y)<std::sqrt(rangeXYZ[0]*rangeXYZ[0]+rangeXYZ[2]*rangeXYZ[2]) && z>0 && z<5) return -1.0;
        if (z>-5 && z<5) return -1.0;
        return 1.0;};
    auto funObj001 = [&rangeObj001](double x,double y,double z)->double{
        if(x>rangeObj001[0] && x<rangeObj001[1]  && y>rangeObj001[2]  && y<rangeObj001[3]  && z>rangeObj001[4]  && z<rangeObj001[5] ) return -1.0;
        return 1.0;};
    auto funObj002 = [&rangeObj002](double x,double y,double z)->double{
        if(x>rangeObj002[0] && x<rangeObj002[1]  && y>rangeObj002[2]  && y<rangeObj002[3]  && z>rangeObj002[4]  && z<rangeObj002[5] ) return -1.0;
        return 1.0;};

    auto funSource = [&rangeXYZ](double x,double y,double z)->double{
        if (z>-25 && z<-15) return -1.0;
        return 1.0;};

    octree.subdivideWithMetralFunc((uint64_t)7,(uint64_t)7, 0.01, rangeXYZ, 6, funGround);
    octree.subdivideWithMetralFunc((uint64_t)8,(uint64_t)8, 1e-6, rangeSource, 6, funSource);
    // octree.subdivideWithMetralFunc((uint64_t)9,(uint64_t)9, 0.1, rangeObj001, 6, funObj001);
    int innerDepth = 9;
    octree.subdivideWithMetralFunc((uint64_t)9,(uint64_t)9, 0.1, rangeObj002, 6, funObj002, innerDepth);

    int64_t maxDepth=20; int64_t minDepth=4;
    octree.subdivideByECcheck(1e-2, maxDepth, minDepth);
    octree.subdivideBalanced();
    auto funObj002_cellsEC = [&rangeObj001, &rangeObj002](double x,double y,double z)->double{
        if(x>rangeObj002[0] && x<rangeObj002[1]  && y>rangeObj002[2]  && y<rangeObj002[3]  && z>rangeObj002[4]  && z<rangeObj002[5]){
            return 0.1;
        }else if(x>rangeObj001[0] && x<rangeObj001[1]  && y>rangeObj001[2]  && y<rangeObj001[3]  && z>rangeObj001[4]  && z<rangeObj001[5])
        {   
            return 0.1;
        }else if(z>0){
            return 0.01;
        }else{
            return 0.01;
        }
    };
    octree.setMetrialWithFunc(funObj002_cellsEC); 
    octree.updateIndex();
}


void makeOctree_obj001_Newman1995(OctreeVFEMmpi &octree){
    double halfXYZ = 1.25*std::pow(2,10);
    vec3 halfSize(halfXYZ, halfXYZ, halfXYZ);
    vec3 center(0., 0., 0.);
    int64_t maxDepth=20;//6
    int64_t minDepth=4;
    auto funGroundAirNewman1995 = [](double x,double y,double z)->double{
        double R = std::sqrt(x*x+y*y);
        if (R<160 && z>0 && z<6) return -1.0;
        return 1.0;};
    auto obj001Newman1995 = [](double x,double y,double z)->double{
        if(x>-10 && x<10 && y>-100 && y<100 && z>50 && z<125) return -1.0;
        return 1.0;};
    auto funSourceNewman1995 = [](double x,double y,double z)->double{
        if (x>-160 &&x<160 && y>-20 &&y<20 && z>-25 && z<-15) return -1.0;
        return 1.0;};
    double rangeGroundNewman1995[6]={-160, 160, -20, 20, -5, 5};
    octree.subdivideWithMetralFunc((uint64_t)9, (uint64_t)9, 0.01, rangeGroundNewman1995, 6, funGroundAirNewman1995);
    double rangeObj001Newman1995[6]={-10, 10,-100,100, 50, 125};
    octree.subdivideWithMetralFunc((uint64_t)9, (uint64_t)9, 1.0, rangeObj001Newman1995, 6, obj001Newman1995);
    // double rangeSourceNewman1995[6]={-160, 160, -5, 5, -25,-15};
    // octree.subdivideWithMetralFunc((uint64_t)9, (uint64_t)9, 1e-6, rangeSourceNewman1995, 6, funSourceNewman1995);
    octree.subdivideByECcheck(1e-2, maxDepth, 2);
    octree.subdivideBalanced();
    auto cellEC_obj001Newman1995 = [](double x,double y,double z)->double{
        if(x>-10 && x<10 && y>-100 && y<100 && z>50 && z<125){   
            return 1.0;
        }else if(z>0){
            return 0.01;
        }else{
            return 1e-6;}};
    octree.setMetrialWithFunc(cellEC_obj001Newman1995); 
    octree.updateIndex();
}

void setTotalSource_obj001Newman(OctreeVFEMmpi &octree){
    uint64_t nPt = 1;
    uint64_t nFreqs = 1;
    bool runLoop = true;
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
    delete[] multiTarget_Dir;
    delete[] multiSource_IsMagDipole;
    delete[] multiSource_Dir;
    delete[] multiSource_Loc;
    delete[] multiTarget_Loc;
    delete[] multi_momentForEachSource;
    delete[] multi_freqsForEachSource;
}

void setTotalSource_obj001_inversion(OctreeVFEMmpi &octree){
    uint64_t nPt = 1;
    uint64_t nFreqs = 1;
    bool runLoop = true;
    bool Freq_More = true;
    if (runLoop) nPt=21*21;
    if (Freq_More) nFreqs=2;
       
    double *multiSource_Loc = new double[3*nPt]{0.0};
    double *multiSource_Dir = new double[3*nPt]{0.0};
    double *multiTarget_Loc = new double[3*nPt]{0.0};
    double *multiTarget_Dir = new double[3*nPt]{0.0};
    int *multiSource_IsMagDipole = new int[nPt]{1};

    double x,y;
    for(uint64_t i=0; i<nPt; i++){
        y = ((int)(i/21))*30-300;
        x = ((int)(i%21))*30-300;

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
    //==========================================
    octree.setMultiPointInfo(Eigen::Map<Eigen::MatrixXd> (multiSource_Loc, 3, nPt),
                        Eigen::Map<Eigen::MatrixXd> (multiSource_Dir, 3, nPt),
                        Eigen::Map<Eigen::MatrixXd> (multiTarget_Loc, 3, nPt),
                        Eigen::Map<Eigen::MatrixXd> (multiTarget_Dir, 3, nPt),
                        Eigen::Map<Eigen::MatrixXi> (multiSource_IsMagDipole, 1, nPt));
    
    double *multi_momentForEachSource = new double[nFreqs]{1.0};
    double *multi_freqsForEachSource = new double[nFreqs]{900.0};
    if (Freq_More){
        multi_freqsForEachSource[0] = 900.0;
        multi_freqsForEachSource[1] = 100.0;
        multi_momentForEachSource[0] = 1.0;
        multi_momentForEachSource[1] = 1.0;
    }else{
        multi_freqsForEachSource[0] = 900.0;
        multi_momentForEachSource[0] = 1.0;
    }
    octree.setInfoForEachSource(Eigen::Map<Eigen::MatrixXd> (multi_momentForEachSource, 1, nFreqs),
                            Eigen::Map<Eigen::MatrixXd> (multi_freqsForEachSource, 1, nFreqs));
    octree.setBackgroundEC(1e-6);
    octree.setIntegralRangeForMultiPoint(-300, 300, -300, 300, 0, 300);//x_min, x_max, y_min, y_max, z_min, z_max
    delete[] multiTarget_Dir;
    delete[] multiSource_IsMagDipole;
    delete[] multiSource_Dir;
    delete[] multiSource_Loc;
    delete[] multiTarget_Loc;
    delete[] multi_momentForEachSource;
    delete[] multi_freqsForEachSource;
}

void test_Obj001_multiPtMPI_hostProcess_inversion(OctreeVFEMmpi &octree, bool isRUNinversion=true) {
    bool IsSymmetric=true;
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    if(!isRUNinversion){//生成数据
        octree.logger->info("========================================");
        octree.logger->info("==========!!!   Forward   !!!===========");
        octree.logger->info("========================================");
        octree.logger->info("setTotalSource_obj001_inversion");//手动设置信息
        // setTotalSource_obj001Newman(octree);
        setTotalSource_obj001_inversion(octree);
        octree.logger->info("gatherSimulationInfo");//测点信息同步到全部节点
        octree.gatherSimulationInfo();
        octree.logger->info("runPredictionParallel");
        octree.runPredictionParallel(IsSymmetric, true);
        octree.saveObsData("./outs/obj002_multi_obsData.csv");
    }else{
        octree.logger->info("========================================");
        octree.logger->info("==========!!!  Inversion  !!!===========");
        octree.logger->info("========================================");
        //读取数据（包括源位置频率）
        octree.logger->info("readObsData and sourceInfo...");
        octree.readObsData("./outs/obj002_multi_obsData.csv");
        double xyFootPrint=300.0;
        octree.setIntegralRangeForMultiPoint(-xyFootPrint, xyFootPrint, -xyFootPrint, xyFootPrint, 0, 300);//设置积分区间
        octree.setBackgroundEC(1e-6);//设置背景电导率
        //测点信息同步到全部节点
        octree.gatherSimulationInfo();

//设置初始模型
        octree.logger->info("setECrange...");
        octree.setECrange(0.5, 1e-3);//设置电导率变化范围（）必须首先，初始模型和参考模型会根据这两个值改变
        Eigen::MatrixXcd XRef(octree.modelSize, 1);
        octree.setObsDataFilename("./outs/reConstructedData/reconData.csv");
        XRef.setOnes();
        XRef *= 1e-2;//背景电导率
        octree.logger->info("setRefModel...");
        octree.setRefModel(XRef);//设置参考模型@ 第一次反演不能用
        octree.logger->info("setInvInitModel...");
        Eigen::MatrixXcd XInit(octree.modelSize, 1);
        XInit.setOnes();
        XInit *= 0.02;//初始电导率
        octree.setInvInitModel(XInit);//设置初始模型

#if true
        octree.logger->info("测试 EC log range 是否正常...");
        octree.logger->info("EC max:{}, min:{}", octree.maxSigma, octree.minSigma);
        Eigen::VectorXcd tInEC(5);
        tInEC << 2e-3, 1e-2, 1e-1, 1e0, 9;
        octree.logger->info("ECvec real: {},{},{},{},{}", tInEC[0].real(), tInEC[1].real(), tInEC[2].real(), tInEC[3].real(), tInEC[4].real());
        octree.logger->info("ECvec imag: {},{},{},{},{}", tInEC[0].imag(), tInEC[1].imag(), tInEC[2].imag(), tInEC[3].imag(), tInEC[4].imag());
        Eigen::VectorXcd tEClog = octree.EC2lnEC(tInEC);
        octree.logger->info("EClog real: {},{},{},{},{}", tEClog[0].real(), tEClog[1].real(), tEClog[2].real(), tEClog[3].real(), tEClog[4].real());
        octree.logger->info("EClog imag: {},{},{},{},{}", tEClog[0].imag(), tEClog[1].imag(), tEClog[2].imag(), tEClog[3].imag(), tEClog[4].imag());
        Eigen::VectorXcd tEC2 = octree.lnEC2EC(tEClog);
        octree.logger->info("EC2ve real: {},{},{},{},{}", tEC2[0].real(), tEC2[1].real(), tEC2[2].real(), tEC2[3].real(), tEC2[4].real());
        octree.logger->info("EC2ve imag: {},{},{},{},{}", tEC2[0].imag(), tEC2[1].imag(), tEC2[2].imag(), tEC2[3].imag(), tEC2[4].imag());
        Eigen::VectorXcd tECplnEC = octree.EC_partial_lnEC(tEClog);
        octree.logger->info("pEC real: {},{},{},{},{}", tECplnEC[0].real(), tECplnEC[1].real(), tECplnEC[2].real(), tECplnEC[3].real(), tECplnEC[4].real());
        octree.logger->info("pEC imag: {},{},{},{},{}", tECplnEC[0].imag(), tECplnEC[1].imag(), tECplnEC[2].imag(), tECplnEC[3].imag(), tECplnEC[4].imag());
#endif
        octree.logger->info("setlambda...");
        octree.setlambda(1.0, 1.0, 1.0, 1.0);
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
        }else if (task == SMWSOLVER::MPI_TASK_SOLVE_SYM || task == SMWSOLVER::MPI_TASK_SOLVE_NOTSYM) { //反演协同// 对称矩阵，非对称矩阵
            SMWSOLVER::ShermanMorrisonWooduryInvOnceLocal(MPI_COMM_WORLD);
        }else if (task>= SMWpp::MPI_TASK_SHIFT && task < SMWpp::MPI_TASK_SHIFT + SMWpp::MPI_TASK_TYPE_NUM) { //反演协同// 对称矩阵，非对称矩阵
            SMWpp::dispatch_by_concept(task-static_cast<int>(SMWpp::MPI_TASK_SHIFT), MPI_COMM_WORLD);
        }else{
            continue;
        }
    }
    printf("Process %d finished.\n", rank);
}


void smallTest(){//可以随时删除
    static std::shared_ptr<spdlog::logger> _logger = spdlog::get(GLOBAL_LOGGER_JINTAI);
    double halfXYZ = 2;
    vec3 halfSize(halfXYZ, halfXYZ, halfXYZ);
    vec3 center(0., 0., 0.);
    int64_t maxDepth=6;//6
    int64_t minDepth=1;
    _logger->info("generate small octree...");
    OctreeVFEMmpi octree(center, 1e-6, halfSize, maxDepth, minDepth);
    _logger->info("generate small octree... finished");
    _logger->info("suddivide one cell...");
    octree.root->childrenPtr[1]->subdivide(3, 2);
    _logger->info("suddivide one cell... finished");
    // _logger->info("toVTKFile...");
    // octree.toVTKFile("./outs/smallTestOctree.vtk");
    // _logger->info("toVTKFile... finished");
    _logger->info("getNeighborCell...");
    OcTreeCell* neighborCell[6];//指针数组
    octree.root->childrenPtr[0]->getNeighborCell(neighborCell, 6);
    _logger->info("print neighborCell...");
    for(int i=0; i<6; i++){
        if (neighborCell[i] != nullptr) {
            _logger->info("neighborCell {}, depth:{},  is {}", i, neighborCell[i]->depth, neighborCell[i]->mortonCode);
            if (neighborCell[i]->childrenPtr!= nullptr) {
                for(int j=0; j<8; j++){
                    _logger->info("child {}, depth:{}, is {}", i,neighborCell[i]->childrenPtr[j]->depth,  neighborCell[i]->childrenPtr[j]->mortonCode);
                }
            }
        }
    }

    int len = 10;
    Eigen::VectorXd A(len);
    A.setRandom();
    Eigen::VectorXd B(2*A.size());
    _logger->info("A: ++++++++++++++");
    B.segment(0, A.size()) = A;
    _logger->info("A: part A++++++++++++++");
    B.segment(A.size(), A.size()) = A;
    _logger->info("A: part B++++++++++++++");
    // try{
    //     _logger->error("meet error...");
    //     throw std::runtime_error("test error");
    //     _logger->error("meet error...");
    // } catch (const std::runtime_error& e) {
    //     _logger->error("catched std::runtime_error...");
    // }catch (...){
    //     _logger->error("catched default error...");
    // }

}

bool testSolver(){
    static std::shared_ptr<spdlog::logger> _logger = spdlog::get(GLOBAL_LOGGER_JINTAI);
    
    int rank,size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    MUMPSEigenSolver mumpsSolver(MPI_COMM_WORLD, true);//创建求解器实例//全部的processor都需要创建
    if (rank==0){
        _logger->info("testSolver...");
        Eigen::SparseMatrix<COMPLEX128_t> spMat(10000, 10000);
        spMat.setIdentity();
        mumpsSolver.sparseMatrix = spMat.triangularView<Eigen::Upper>();
        mumpsSolver.analysisAndFactorization();//step 01 // eq01 eq02
        _logger->info("testSolver... finished");
    }else{
        mumpsSolver.analysisAndFactorization();//step 01 // eq01 eq02
    }
    
    return true;
}

int main(int argc, char** argv) {
    
    //===============================================================
    // spd logger 创建一个文件输出目标 #include "spdlog/sinks/basic_file_sink.h"
    auto file_sink = std::make_shared<spdlog::sinks::basic_file_sink_mt>("logs/mpiOctree-log.log", true);
    // 创建一个控制台输出目标 #include "spdlog/sinks/stdout_color_sinks.h"
    auto console_sink = std::make_shared<spdlog::sinks::stdout_color_sink_mt>();
    // 创建一个日志记录器，将文件输出目标和控制台输出目标都传递给它
    auto my_logger = std::make_shared<spdlog::logger>(GLOBAL_LOGGER_JINTAI, spdlog::sinks_init_list{file_sink, console_sink});
    // my_logger->set_pattern("[%n] [%Y-%m-%d %H:%M:%S.%e] [%L] [%t]  %v"); // %l 是日志类型， %L是日志级别缩写
    my_logger->set_pattern("[%Y-%m-%d %H:%M:%S.%e] [%5!l] [%t]  %v"); //%5!l 长度5截断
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
    // 设置 MPI 错误处理程序为抛出异常
    MPI_Comm_set_errhandler(MPI_COMM_WORLD, MPI::ERRORS_THROW_EXCEPTIONS);
    if (rank==0){
        smallTest();
        // testMPI_inversion();
    }
    //===============================================================
    //info
    if (rank==0){
        my_logger->info("================================================================");
        my_logger->info("==========               NEW MPI RUN               =============");
        my_logger->info("================================================================");
        my_logger->info("手动设置IE高斯积分点数? MANUAL_GAUSS_INTEGRAL_PTNUM: {}", MANUAL_GAUSS_INTEGRAL_PTNUM?MANUAL_GAUSS_INTEGRAL_PTNUM:false);
        my_logger->info("模型单元只设置非空气？ MODEL_IS_ONLY_NOT_AIR: {}", MODEL_IS_ONLY_NOT_AIR);
    }//end if (rank==0)
    //===============================================================
    bool mpiDebug=false;
    bool runINV =false;//是否进行反演
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--inv") {
            runINV = true;
        } else if (std::string(argv[i]) == "--debug") {
            mpiDebug = true;
        }
    }
    if(mpiDebug) {
        Sleep(30000);//等30秒
    }
    bool isNewPlan=true;
    bool runLOOP = false;
    bool isEvalAdjoint=true;

    double halfXYZ = 1.0*std::pow(2,10);
    vec3 halfSize(halfXYZ, halfXYZ, halfXYZ);
    vec3 center(0., 0., 0.);
    int64_t maxDepth=20;//6
    int64_t minDepth=4;
    OctreeVFEMmpi octree(center, 1e-6, halfSize, maxDepth, minDepth);
    octree.logger = spdlog::get(GLOBAL_LOGGER_JINTAI);
    //设置网格
    // makeOctree_beautiful(octree); //double halfXYZ = 1.0*std::pow(2,11);
    // char *outGrid = "./outs/makeOctree_beautiful.vtk";
    char* outGrid = "./outs/testOctree.vtk";
    // makeOctree_obj002_inv(octree);
    if (runINV){
        makeOctree_obj002_homogenious_inv(octree);
    }else{
        makeOctree_obj002_homogenious(octree);
    }
    // makeOctree_obj001_1W7(octree);
    if (rank == 0) { // output octree
        octree.toVTKFile(outGrid);
        octree.logger->info("outGrid is:{}", outGrid);
    }

    if (rank == 0) {
        my_logger->info("================================================================");
        my_logger->info("==========               QUEST START               =============");
        my_logger->info("================================================================");
        my_logger->info("执行反演？ runINV: {}", runINV);
        test_Obj001_multiPtMPI_hostProcess_inversion(octree, runINV);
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

