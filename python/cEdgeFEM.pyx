# cython: language_level=3str
# distutils: language = c++
# distutils: define_macros=NPY_NO_DEPRECATED_API=NPY_1_7_API_VERSION
import numpy as np
cimport numpy as np #include_dirs=[numpy.get_include()],
np.import_array() #应该是说只要cimport numpy ,就加上这句

from cEdgeFEM cimport Node as cNode
from cEdgeFEM cimport Edge as cEdge
from cEdgeFEM cimport hexEdgeElem as cElem
from cEdgeFEM cimport hexSystem as cSystem
from libcpp.vector cimport vector
from libcpp.complex cimport *

#重新定义一个
cdef class cyNode:
    cdef cNode *_cthisPtr
    def __cinit__(self, list coord):
        if len(coord)!=3:
            raise AttributeError("Node dimention should be 3!")
        self._cthisPtr =new cNode(coord[0],coord[1],coord[2])
    def __dealloc__(self):
        del self._cthisPtr
    def __repr__(self):
        return "Node:%r" % (self.coord, )
    #定义外部访问的函数
    # Attribute access
    @property
    def x(self):
        return self._cthisPtr[0].x
    @x.setter
    def x(self, double newVal):
        self._cthisPtr[0].x = newVal

    # Attribute access
    @property
    def y(self):
        return self._cthisPtr[0].y
    @y.setter
    def y(self, double newVal):
        self._cthisPtr[0].y = newVal

    # Attribute access
    @property
    def z(self):
        return self._cthisPtr[0].z
    @z.setter
    def z(self, double newVal):
        self._cthisPtr[0].z = newVal

    # Attribute access
    @property
    def id(self):
        return self._cthisPtr[0].id
    @id.setter
    def id(self, int newVal):
        self._cthisPtr[0].id = newVal

    # Attribute access
    @property
    def coord(self):
        return (self._cthisPtr[0].x,self._cthisPtr[0].y,self._cthisPtr[0].z)


cdef class cyEdge:
    cdef cEdge *_cthisPtr
    cdef cyNode _refPtA
    cdef cyNode _refPtB
    def __cinit__(self, cyNode nodeStart, cyNode nodeEnd):
        self._cthisPtr = new cEdge(nodeStart._cthisPtr[0], nodeEnd._cthisPtr[0])
        self._refPtA = nodeStart
        self._refPtB = nodeEnd
    def __dealloc__(self):
        del self._cthisPtr
    # Attribute access
    @property
    def id(self):
        return self._cthisPtr[0].id
    @id.setter
    def id(self, int newVal):
        self._cthisPtr[0].id = newVal

    @property
    def ptA(self):
        return self._refPtA
    @property
    def ptB(self):
        return self._refPtB

    @property
    def center(self):
        #必须有构造一个空构造函数，没有只能用指针创建对象
        cdef cNode nodeThis = self._cthisPtr[0].center() 
        return [nodeThis.x,nodeThis.y,nodeThis.z]
    @property
    def dirNorm(self):
        cdef cNode nodeThis = self._cthisPtr[0].dirNorm()
        return [nodeThis.x,nodeThis.y,nodeThis.z]


cdef class cyElem:
    cdef cElem *_cthisPtr
    # cdef vector[cEdge] _ref_cyedges #cyedge list类型
    def __cinit__(self, cyEdge edge00, cyEdge edge01, cyEdge edge02, cyEdge edge03,
                        cyEdge edge04, cyEdge edge05, cyEdge edge06, cyEdge edge07,
                        cyEdge edge08, cyEdge edge09, cyEdge edge10, cyEdge edge11):
        self._cthisPtr =new cElem(edge00._cthisPtr[0], edge01._cthisPtr[0],
                                    edge02._cthisPtr[0],edge03._cthisPtr[0],
                                    edge04._cthisPtr[0],edge05._cthisPtr[0],
                                    edge06._cthisPtr[0],edge07._cthisPtr[0],
                                    edge08._cthisPtr[0],edge09._cthisPtr[0],
                                    edge10._cthisPtr[0],edge11._cthisPtr[0])
    def __dealloc__(self):
        del self._cthisPtr
    #wrap functions:
    def naturalCoordOf(self, cyNode global_coord):
        cdef np.ndarray[double, ndim=1, mode="c"] inLoc= np.array([global_coord.x,
                                                                global_coord.y,
                                                                global_coord.z], dtype = np.double)
        cdef np.ndarray[double, ndim=1, mode="c"] outLoc= np.empty(3, dtype = np.double)
        self._cthisPtr[0].naturalCoordOf(<double *> &inLoc[0], <double *> &outLoc[0])
        return (outLoc[0],outLoc[1],outLoc[2])
    def edgeNaturalCoord(self, int edgeID):
        cdef np.ndarray[double, ndim=1, mode="c"] outLoc= np.empty(3, dtype = np.double)
        self._cthisPtr[0].edgeNaturalCoord(edgeID, <double *> &outLoc[0])
        return (outLoc[0],outLoc[1],outLoc[2])
    def baseFun(self, cyNode natural_coord):
        cdef np.ndarray[double, ndim=1, mode="c"] inLoc= np.array([natural_coord.x,
                                                                natural_coord.y,
                                                                natural_coord.z], dtype = np.double)
        cdef np.ndarray[double, ndim=2, mode="c"] outNdarr= np.ascontiguousarray(np.zeros((12,3), dtype = np.double))
        self._cthisPtr[0].baseFun(<double*> &inLoc[0], <double*> &outNdarr[0,0])
        return outNdarr
    def baseFun_Curl(self, cyNode natural_coord):
        cdef np.ndarray[double, ndim=1, mode="c"] inLoc= np.array([natural_coord.x,
                                                                natural_coord.y,
                                                                natural_coord.z], dtype = np.double)
        cdef np.ndarray[double, ndim=2, mode="c"] outNdarr= np.ascontiguousarray(np.zeros((12,3), dtype = np.double))
        self._cthisPtr[0].baseFun_Curl(<double*> &inLoc[0], <double*> &outNdarr[0,0])
        return outNdarr
    # Attribute access
    @property
    def id(self):
        return self._cthisPtr[0].id
    @id.setter
    def id(self, int newVal):
        self._cthisPtr[0].id = newVal
    @property
    def center(self):
        return cyNode([self._cthisPtr[0].center.x, self._cthisPtr[0].center.y, self._cthisPtr[0].center.z])
    @property
    def edgeLen(self):
        return cyNode([self._cthisPtr[0].edgeLen.x, self._cthisPtr[0].edgeLen.y, self._cthisPtr[0].edgeLen.z])
    @property 
    def sigma(self):
        return self._cthisPtr[0].sigma
    @property 
    def mur(self):
        return self._cthisPtr[0].mur
    @sigma.setter 
    def sigma(self, double newVal):
        self._cthisPtr[0].sigma = newVal
    @mur.setter 
    def mur(self, double newVal):
        self._cthisPtr[0].mur=newVal
    @property
    def detJ(self):
        return self._cthisPtr[0].detJ()
    @property
    def Emat(self):
        cdef np.ndarray[double, ndim=2, mode="c"] outNdarr = np.ascontiguousarray(np.zeros((12,12), dtype = np.double))
        self._cthisPtr[0].Emat(<double *> &outNdarr[0,0], np.size(outNdarr))
        return outNdarr
    @property
    def Fmat(self):
        cdef np.ndarray[double, ndim=2, mode="c"] outNdarr = np.ascontiguousarray(np.zeros((12,12), dtype = np.double))
        self._cthisPtr[0].Fmat(<double *> &outNdarr[0,0], np.size(outNdarr))
        return outNdarr
cdef class cySystem:
    cdef cSystem *_cthisPtr
    def __cinit__(self, 
                np.ndarray[double] xCoord,
                np.ndarray[double] yCoord,
                np.ndarray[double] zCoord,
                np.ndarray[double] sourceLoc, 
                double sourceI = 1.0,
                double sourceArea =1.0,
                double sourceFreq =1.0,
                double airSigma = 1e-6,
                double groundSigma = 1e-2):
        cdef np.ndarray[double, ndim=1, mode="c"] c_xCoord = np.ascontiguousarray(xCoord)
        cdef np.ndarray[double, ndim=1, mode="c"] c_yCoord = np.ascontiguousarray(yCoord)
        cdef np.ndarray[double, ndim=1, mode="c"] c_zCoord = np.ascontiguousarray(zCoord)
        cdef np.ndarray[double, ndim=1, mode="c"] c_sourceLoc = np.ascontiguousarray(sourceLoc)
        self._cthisPtr = new cSystem(
                            <double *> &c_xCoord[0], <size_t> np.size(c_xCoord),
                            <double *> &c_yCoord[0], <size_t> np.size(c_yCoord),
                            <double *> &c_zCoord[0], <size_t> np.size(c_zCoord),
                            <double *> &c_sourceLoc[0], <size_t> np.size(c_sourceLoc),
                            sourceI,sourceArea,sourceFreq,
                            airSigma,groundSigma)

    def __dealloc__(self):
        del self._cthisPtr #调用析构函数
    def assignSigma(self, double newSigma,
                        double xmin, double xmax,
                        double ymin, double ymax,
                        double zmin, double zmax):
        self._cthisPtr[0].assignSigma(newSigma, xmin, xmax, ymin, ymax, zmin, zmax)
    def clac_system_matrix_VMD(self):
        self._cthisPtr[0].clac_system_matrix_VMD()
    def get_UpperMatrix_triplet(self):
        cdef size_t  UpperNonZeroNum = self._cthisPtr[0].return_NNZofUpperMat()
        cdef np.ndarray[np.int64_t, ndim=1, mode="c"] triplet__rows = np.ascontiguousarray(np.zeros(UpperNonZeroNum, dtype = np.int64))
        cdef np.ndarray[np.int64_t, ndim=1, mode="c"] triplet__cols = np.ascontiguousarray(np.zeros(UpperNonZeroNum, dtype = np.int64))
        cdef np.ndarray[np.double_t, ndim=1, mode="c"] triplet_elemsReal = np.ascontiguousarray(np.zeros(UpperNonZeroNum, dtype = np.double))
        cdef np.ndarray[np.double_t, ndim=1, mode="c"] triplet_elemsImag = np.ascontiguousarray(np.zeros(UpperNonZeroNum, dtype = np.double))
        for idx in range(UpperNonZeroNum):
            triplet__rows[idx] = self._cthisPtr[0].triplet_rows[idx]
            triplet__cols[idx] = self._cthisPtr[0].triplet_cols[idx]
            triplet_elemsReal[idx] = self._cthisPtr[0].triplet_elems[idx].real
            triplet_elemsImag[idx] = self._cthisPtr[0].triplet_elems[idx].imag
        return triplet__rows,triplet__cols,triplet_elemsReal,triplet_elemsImag
    def get_rhs_values(self):
        cdef np.ndarray[np.double_t, ndim=1, mode="c"] rhs_elemsReal = np.ascontiguousarray(np.zeros(self._cthisPtr[0].rhs_size, dtype = np.double))
        cdef np.ndarray[np.double_t, ndim=1, mode="c"] rhs_elemsImag = np.ascontiguousarray(np.zeros(self._cthisPtr[0].rhs_size, dtype = np.double))
        for idx in range(self._cthisPtr[0].rhs_size):
            rhs_elemsReal[idx] = self._cthisPtr[0].rhs_elems[idx].real
            rhs_elemsImag[idx] = self._cthisPtr[0].rhs_elems[idx].imag
        return rhs_elemsReal,rhs_elemsImag
    def distributeEs_FromRhs(self,np.ndarray[double] rhs_elemsReal, np.ndarray[double] rhs_elemsImag ):
        cdef np.ndarray[np.complex128_t, ndim=1, mode="c"] EsValue = rhs_elemsReal+1j*rhs_elemsImag
        self._cthisPtr[0].assignEs(<COMPLEX128_t*> &EsValue[0], self._cthisPtr[0].rhs_size)
        self._cthisPtr[0].distributeEs()
    def getField_Ep(self, np.ndarray[double] LocArr):
        cdef np.ndarray[np.complex128_t, ndim=1, mode="c"] outField = np.ascontiguousarray(np.zeros(3, dtype = np.complex128))
        self._cthisPtr[0].getField_Ep(<double*>&LocArr[0], 3, <COMPLEX128_t*>&outField[0],3)
        return outField
    def getField_Hp(self, np.ndarray[double] LocArr):
        cdef np.ndarray[np.complex128_t, ndim=1, mode="c"] outField = np.ascontiguousarray(np.zeros(3, dtype = np.complex128))
        self._cthisPtr[0].getField_Hp(<double*>&LocArr[0], 3, <COMPLEX128_t*>&outField[0],3)
        return outField
    def getField_Es(self, np.ndarray[double] LocArr):
        cdef np.ndarray[np.complex128_t, ndim=1, mode="c"] outField = np.ascontiguousarray(np.zeros(3, dtype = np.complex128))
        self._cthisPtr[0].getField_Es(<double*>&LocArr[0], 3, <COMPLEX128_t*>&outField[0],3)
        return outField
    def getField_Hs(self, np.ndarray[double] LocArr):
        cdef np.ndarray[np.complex128_t, ndim=1, mode="c"] outField = np.ascontiguousarray(np.zeros(3, dtype = np.complex128))
        self._cthisPtr[0].getField_Hs(<double*>&LocArr[0], 3, <COMPLEX128_t*>&outField[0],3)
        return outField
    
    def getHsField_greenIntgral(self, np.ndarray[double] LocArr,
                    double xIntRange_min = -400., double xIntRange_max = 400.,
                    double yIntRange_min = -400., double yIntRange_max = 400.,
                    double zIntRange_min = 0., double zIntRange_max = 400.):
        cdef np.ndarray[np.complex128_t, ndim=1, mode="c"] outField = np.ascontiguousarray(np.zeros(3, dtype = np.complex128))
        self._cthisPtr[0].getHsField_greenIntgral(<double *>&LocArr[0], 3,
                                            <COMPLEX128_t *>&outField[0], 3,
                                            xIntRange_min,xIntRange_max,
                                            yIntRange_min,yIntRange_max,
                                            zIntRange_min,zIntRange_max)
        return outField
    def get_NNZofMatrix(self):
        return self._cthisPtr[0].return_NNZofMatrix()
    def get_NNZofUpperMat(self):
        return self._cthisPtr[0].return_NNZofUpperMat()
    @property
    def rhs_size(self):
        return self._cthisPtr[0].rhs_size