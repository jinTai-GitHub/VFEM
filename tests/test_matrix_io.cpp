#include "../src/matrix_io.hpp"
#include <iostream>

int main() {
    Eigen::MatrixXcd jacobi_E,jacobi_E1, jacobi_L, jacobi_L1;
    Eigen::MatrixXcd blockVts_AEM, blockVts_AEM1;
    std::string saveJacobi_E = "./outs/AEM/jacobi_E_planA.bin";
    std::string saveJacobi_L = "./outs/AEM/jacobi_L_planA.bin";
    std::string saveJacobi_E1 = "./outs/AEM/jacobi_E_planB.bin";
    std::string saveJacobi_L1 = "./outs/AEM/jacobi_L_planB.bin";
    std::string saveBlockVts_AEM = "./outs/AEM/block_Vts_AEM_0_0.mtx";
    std::string saveBlockVts_AEM1 = "./outs/AEM/block_Vts_AEM1_0.mtx";
    std::string Ep_AEM = "./tempData/freqIndice_0/mmap_files_matEp.mtx";
    std::string Ep_AEM1 = "./outs/AEM/jacobi_saveEp.bin";

    if(!readMatrix(saveJacobi_E, jacobi_E, false)) std::cerr << "Read failed!" << std::endl;
    if(!readMatrix(saveJacobi_L, jacobi_L, false)) std::cerr << "Read failed!" << std::endl;
    if(!readMatrix(saveJacobi_E1, jacobi_E1, false)) std::cerr << "Read failed!" << std::endl;
    if(!readMatrix(saveJacobi_L1, jacobi_L1, false)) std::cerr << "Read failed!" << std::endl;
    if(!readMatrix(saveBlockVts_AEM, blockVts_AEM, true)) std::cerr << "Read failed!" << std::endl;
    if(!readMatrix(saveBlockVts_AEM1, blockVts_AEM1, true)) std::cerr << "Read failed!" << std::endl;

    Eigen::MatrixXcd AEM_div = blockVts_AEM.array() / blockVts_AEM1.array();
    Eigen::MatrixXcd E_div = jacobi_E.array() / jacobi_E1.array();


    std::cout << "saveBlockVts_AEM  :\n"<<blockVts_AEM.block(0,0,5,5) << std::endl;
    std::cout << "saveBlockVts_AEM1 :\n"<<blockVts_AEM1.block(0,0,5,5) << std::endl;
    std::cout << "AEM_div           :\n"<<AEM_div.block(0,0,5,5) << std::endl;
    std::cout << "E_div             :\n"<<E_div.block(0,0,5,5) << std::endl;
    std::cout << "Matrix E :\n"<<jacobi_E.block(0,0,5,5) << std::endl;
    std::cout << "Matrix E1:\n"<<jacobi_E1.block(0,0,5,5) << std::endl;

    int ROW = jacobi_E.rows(), COL = jacobi_E.cols();
    int BlockSize = 50;
    int BlockROW = 63;
    for (int i = 0; i < 21; i++) {
        int stCol = i * BlockSize;
        int remainCols = COL - stCol;
        if (remainCols > BlockSize) remainCols = BlockSize;
        std::cout << "Matrix E.block[" << i << "].norm: E:" << jacobi_E.block(0, i*BlockSize, BlockROW, remainCols).norm() <<
                     ", E1:" << jacobi_E1.block(0, i*BlockSize, BlockROW, remainCols).norm() << std::endl;
    }

    Eigen::MatrixXcd EpAEM, EpAEM1;
    if(!readMatrix(Ep_AEM, EpAEM, true)) std::cerr << "Read failed!" << std::endl;
    if(!readMatrix(Ep_AEM1, EpAEM1, true)) std::cerr << "Read failed!" << std::endl;

    std::cout << "Ep_AEM norm: " << EpAEM.norm() << ", Ep_AEM1 norm: " << EpAEM1.norm() << std::endl;
    std::cout << "finished" << std::endl;
    return 0;
}