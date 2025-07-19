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
    // std::cout << "Matrix L :\n"<<jacobi_L.block(0,0,5,5) << std::endl;
    // std::cout << "Matrix L1:\n"<<jacobi_L1.block(0,0,5,5) << std::endl;

// Matrix E :
// (6.96326e-10,2.30391e-11) (4.22021e-10,3.95922e-11) (2.42153e-10,5.65829e-11) (1.86777e-11,6.27634e-11) (-2.9135e-11,5.61522e-11)
// (9.27195e-10,3.95717e-11) (5.94763e-10,5.35873e-11) (3.80485e-10,7.60264e-11) (7.29405e-11,8.33994e-11) (2.71936e-11,7.82394e-11)
// (1.14974e-09,6.62065e-11) (8.01938e-10,7.18968e-11) (5.60698e-10,1.00579e-10) (1.29385e-10,1.07868e-10)  (8.11017e-11,1.0494e-10)
// (1.28053e-09,1.06653e-10) (1.03188e-09,9.74333e-11) (7.98566e-10,1.31632e-10) (2.09192e-10,1.35555e-10) (1.51325e-10,1.37042e-10)
// (1.20279e-09,1.59928e-10) (1.25474e-09,1.35345e-10) (1.08271e-09,1.70762e-10) (3.26468e-10,1.66271e-10) (2.51731e-10,1.75685e-10)


// jacobian_myBlocks(0,0)= (6.963260882204065e-10, 2.3039133660727768e-11), CMC.norm=0.021152921185390194, EsEp.norm=1.1819887294058007e-05, Vts.norm=0.0023919737140316267
// jacobian_myBlocks(0,0)= (1.3985086706954199e-09, 1.0246767356510015e-10), CMC.norm=0.021152921185390194, EsEp.norm=1.4524626518664118e-05, Vts.norm=0.003416732353697585
// jacobian_myBlocks(0,0)= (5.32472184227978e-10, 2.563177687447735e-10), CMC.norm=0.021152921185390194, EsEp.norm=1.1797082148637896e-05, Vts.norm=0.004041802426901589
// jacobian_oriTotal(0,0)= (4.6635881128751186e-11, 5.284438742626412e-11), CMC.norm=16832.95983744062, Vts.norm=0.0023919737140316298
// jacobian_oriTotal(0,0)= (7.961828827781538e-11, 1.5303096436200626e-10), CMC.norm=16832.95983744062, Vts.norm=0.0034167323536975817
// jacobian_oriTotal(0,0)= (1.734807443123566e-11, 9.603821141935399e-11), CMC.norm=16832.95983744062, Vts.norm=0.004041802426901587


// jacobian_myBlocks(0,0)= (6.40140400636396e-10, 6.991992766789688e-11), CMC.norm=0.021152921185390194, EsEp.norm=9.461394338467651e-06, Vts.norm=0.002391973714031627
    std::cout << "finished" << std::endl;
    return 0;
}