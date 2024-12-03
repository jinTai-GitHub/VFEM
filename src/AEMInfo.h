#ifndef AEMINFO_H
#define AEMINFO_H
#include <Eigen/Core>

class AEMSourceInfo{
    public:
    bool isMagDipoles;
    double frequency, moments;
    COMPLEX128_t obsValue;
    Eigen::Vector3d sourceLoc, sourceDir, receiverLoc, receiverDir;
    Eigen::Vector3cd obsPPM3d, obsHs3d, obsHp3d;
    Eigen::MatrixXd IE_intRange;
    Eigen::VectorXcd ElecFieldPrimary, ElecFieldSecondary, rhs;
    Eigen::SparseMatrix<COMPLEX128_t> matIntgralEquationOfEs, matIE_partical_x;
    Eigen::MatrixXcd jacobi_E_vecT, jacobi_L_vecT;//shape: (1, this->modelSize) , 行向量，本观测数据对模型的偏导数
    //积分方程矩阵; 
    // Hs = matIntgralEquationOfEs*(ElecFieldSecondary+ElecFieldPrimary)
    //矩阵大小 3*unZipSize
    // Hs = (matIE_partical_x*(ElecFieldSecondary+ElecFieldPrimary)).reshaped(3, modelSize).transpose()*delta_x
    //对x偏导数 3*modelSize x unZipSize
    AEMSourceInfo(){}; // default constructor
    AEMSourceInfo(bool isMagDipoles, double frequency, double moments, Eigen::Vector3d sourceLoc, Eigen::Vector3d sourceDir, Eigen::Vector3d receiverLoc, Eigen::Vector3d receiverDir, Eigen::VectorXd IE_intRange){
        this->isMagDipoles = isMagDipoles;
        this->frequency = frequency;
        this->moments = moments;
        this->sourceLoc = sourceLoc;
        this->sourceDir = sourceDir;
        this->receiverLoc = receiverLoc;
        this->receiverDir = receiverDir;
        assert(IE_intRange.size() == 6);
        this->IE_intRange.resize(6,1);
        this->IE_intRange.coeffRef(0) = IE_intRange.coeff(0);
        this->IE_intRange.coeffRef(1) = IE_intRange.coeff(1);
        this->IE_intRange.coeffRef(2) = IE_intRange.coeff(2);
        this->IE_intRange.coeffRef(3) = IE_intRange.coeff(3);
        this->IE_intRange.coeffRef(4) = IE_intRange.coeff(4);
        this->IE_intRange.coeffRef(5) = IE_intRange.coeff(5);
    };
    AEMSourceInfo(bool isMagDipoles, double frequency, double moments, Eigen::Vector3d sourceLoc, Eigen::Vector3d sourceDir, Eigen::Vector3d receiverLoc, Eigen::Vector3d receiverDir, Eigen::MatrixXd IE_intRange){
        this->isMagDipoles = isMagDipoles;
        this->frequency = frequency;
        this->moments = moments;
        this->sourceLoc = sourceLoc;
        this->sourceDir = sourceDir;
        this->receiverLoc = receiverLoc;
        this->receiverDir = receiverDir;
        assert(IE_intRange.rows() == 6);
        this->IE_intRange.resize(6,1);
        this->IE_intRange.coeffRef(0) = IE_intRange.coeff(0,0);
        this->IE_intRange.coeffRef(1) = IE_intRange.coeff(1,0);
        this->IE_intRange.coeffRef(2) = IE_intRange.coeff(2,0);
        this->IE_intRange.coeffRef(3) = IE_intRange.coeff(3,0);
        this->IE_intRange.coeffRef(4) = IE_intRange.coeff(4,0);
        this->IE_intRange.coeffRef(5) = IE_intRange.coeff(5,0);
    }
};

#endif