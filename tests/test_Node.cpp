#pragma warning (disable:4819)
#include <iostream>
#include <complex>
#include "E:/Documents/Auther_JintaiPhD/code/VFEM/src/VFEM.cpp"
#define SIZE(arr) sizeof(arr) / sizeof(arr[0])
int main(){
    double x=1.0;
    printf("x:%5.4f;\t", x);
    vectorFEM::Node nodeA(0., .0, .0);
    vectorFEM::Node nodeB(.0, .0, 1.);
    printf("nodeA x:%3.2f, y:%3.2f, z:%3.2f;\n", nodeA.x, nodeA.y, nodeA.z);
    printf("nodeA==nodeB?:%d;\n", nodeA==nodeB);

    vectorFEM::Edge edgeAB (nodeA, nodeB);
    printf("length edgeAB: %3.2f;\n", edgeAB.len());
    
    double xyCoord[] = {
        -2563.6987742, -1906.44353644, -1419.58780477, -1058.95392946,
        -791.81772553, -593.93905595, -447.36226366, -338.78686197,
        -258.3606385, -198.78565815, -154.65604307, -121.96743931,
        -97.75365875, -79.817525, -66.5315, -56.69,
        -49.4, -40., -36., -32.,
        -28., -24., -20., -16.,
        -12., -8., -4., 0.,
        4., 8., 12., 16.,
        20., 24., 28., 32.,
        36., 40., 49.4, 56.69,
        66.5315, 79.817525, 97.75365875, 121.96743931,
        154.65604307, 198.78565815, 258.3606385, 338.78686197,
        447.36226366, 593.93905595, 791.81772553, 1058.95392946,
        1419.58780477, 1906.44353644, 2563.6987742};
    double zCoord[] = {
        -2563.6987742, -1906.44353644, -1419.58780477, -1058.95392946,
        -791.81772553, -593.93905595, -447.36226366, -338.78686197,
        -258.3606385, -198.78565815, -154.65604307, -121.96743931,
        -97.75365875, -79.817525, -66.5315, -56.69,
        -49.4, -40., -36., -32.,
        -28., -24., -20., -16.,
        -12., -8., -4., 0.,
        4., 8., 12., 16.,
        20., 24., 28., 32.,
        36., 40., 44., 53.4,
        60.69, 70.5315, 83.817525, 101.75365875,
        125.96743931, 158.65604307, 202.78565815, 262.3606385,
        342.78686197, 451.36226366, 597.93905595, 795.81772553,
        1062.95392946, 1423.58780477, 1910.44353644, 2567.6987742};
    double sourceLoc[] = {0., 0., -30.};
    std::cout << "xyCoordLen: " << SIZE(xyCoord) << std::endl;
    std::cout << "zCoordLen: " << SIZE(zCoord) << std::endl;
    vectorFEM::hexSystem sysA = vectorFEM::hexSystem(xyCoord, (size_t)SIZE(xyCoord),
                                                    xyCoord, (size_t)SIZE(xyCoord),
                                                    zCoord, (size_t)SIZE(zCoord),
                                                    sourceLoc, (size_t)SIZE(sourceLoc),
                                                    1.0, 1.0,
                                                    10000,
                                                    1e-8, 1e-2);
    sysA.assignSigma(0.1,
                    xyCoord[6], xyCoord[48],
                    xyCoord[6], xyCoord[48],
                    zCoord[37], zCoord[38]);
    sysA.clac_system_matrix_VMD();
    std::cout << "  End run: "<< std::endl;
    return 0;
}