# distutils: language = c++
# cython: language_level=3str
ctypedef double complex COMPLEX128_t
# cdef extern from "vectorFEM.h":
#     pass
cdef extern from "E:/Documents/Auther_JintaiPhD/code/VFEM/src/VFEM.cpp":
    pass
cdef extern from "E:/Documents/Auther_JintaiPhD/code/VFEM/src/ElecMagField.h":
    cdef:
        void elecField_VMD_dirZ(double *sourceLocPtr, size_t  sourceLocLen,
                        double *targetLocPtr, size_t  targetLocLen,
                        COMPLEX128_t *outFieldPtr_Ep, size_t  outFieldLen,
                        double sigma0, double iSource,
                        double sSource, double freqSource)
        void elecField_HMD_dirX(double *sourceLocPtr, size_t  sourceLocLen,
                        double *targetLocPtr, size_t  targetLocLen,
                        COMPLEX128_t *outFieldPtr_Ep, size_t  outFieldLen,
                        double sigma0, double iSource,
                        double sSource, double freqSource)
        void magField_VMD_dirZ(double *sourceLocPtr, size_t  sourceLocLen,
                        double *targetLocPtr, size_t  targetLocLen,
                        COMPLEX128_t *outFieldPtr_Hp, size_t  outFieldLen,
                        double sigma0, double iSource,
                        double sSource, double freqSource)
        void magField_HMD_dirX(double *sourceLocPtr, size_t  sourceLocLen,
                        double *targetLocPtr, size_t  targetLocLen,
                        COMPLEX128_t *outFieldPtr_Hp, size_t  outFieldLen,
                        double sigma0, double iSource,
                        double sSource, double freqSource)
cdef extern from "E:/Documents/Auther_JintaiPhD/code/VFEM/src/greenTensor.h":
    cdef:
        void greenTensorH(double *p_source_1d3, size_t psLen_3,
                        double *p_target_1d3, size_t ptLen_3,
                        COMPLEX128_t *outTensor_2d33, size_t outLen_9,
                        double sigma0, double freqSource)
# Declare the class with cdef
cdef extern from "E:/Documents/Auther_JintaiPhD/code/VFEM/src/VFEM.h" namespace "vectorFEM":
    cdef cppclass Node:
        size_t id
        double x
        double y
        double z
        Node(double x, double y, double z)  except +
        Node()
        bint operator==(Node& other) #与其他同类是否相等 bool=>bint(cython)


    cdef cppclass Edge:
        size_t id
        Node* nodeStart
        Node* nodeEnd
        COMPLEX128_t Ep
        Edge(Node& nodeStartPtr, Node& nodeEndPtr) except +
        Edge()
        bint operator==(Edge& other) #与其他同类是否相等 bool=>bint(cython)
        Node center()
        Node dirNorm()

    cdef cppclass hexEdgeElem:
        size_t id
        Node center
        Node edgeLen
        Edge* edges
        double sigma
        double mur
        hexEdgeElem() except +
        hexEdgeElem(Edge& edges0, Edge& edges1, Edge& edges2, Edge& edges3,
                            Edge& edges4, Edge& edges5, Edge& edges6, Edge& edges7,
                            Edge& edges8, Edge& edges9, Edge& edges10, Edge& edges11) except +
        #指针
        void naturalCoordOf(double *inLocPtr, double *outLocNaturalPtr)
        void edgeNaturalCoord(size_t edgeID, double *outNaturalCoordPtr)
        void baseFun(double *location, double *outVecFunsPtr)
        void baseFun_Curl(double *locationPtr, double *outVecFunsPtr)

        void Emat(double *outArray2d, size_t lengArr)
        void Fmat(double *outArray2d, size_t lengArr)
        
        double detJ()
    cdef cppclass hexSystem:
        double *xCoord
        double *yCoord
        double *zCoord
        size_t xCoordLen
        size_t yCoordLen
        size_t zCoordLen

        Node sourceLoc
        double sourceI
        double sourceArea
        double sourceFreq
        double airSigma
        double groundSigma

        Node *nodesPtr
        Edge *edgesPtr
        hexEdgeElem *elemsPtr
        int *processedEdgeID#record the edgeID exinclude boundary edge, size edgesNum
        size_t reduced_EdgeIdcount# finally equal to: this->systemRhs_size
        size_t nodesNum
        size_t edgesNum
        size_t elemsNum
        bint destory_flag
        
        size_t *triplet_rows
        size_t *triplet_cols
        COMPLEX128_t *triplet_elems
        COMPLEX128_t *rhs_elems
        COMPLEX128_t *Es_elems
        size_t rhs_size

        hexSystem()
        hexSystem(double *xCoord, size_t xCoordLen,
                double *yCoord, size_t yCoordLen,
                double *zCoord, size_t zCoordLen,
                double *sourceLoc , size_t locLen, 
                double sourceI ,
                double sourceArea,
                double sourceFreq ,
                double airSigma ,
                double groundSigma ) except +
        void genElems()
        void assignSigma(double newSigma,
                    double xmin, double xmax,
                    double ymin, double ymax,
                    double zmin, double zmax)
        void clac_system_matrix_VMD()
        void essembleSysMat_and_Rhs_inElem(size_t elemID)
        size_t return_NNZofMatrix()
        size_t return_NNZofUpperMat()
        void assignEs(COMPLEX128_t *inArray1d, size_t arrLength)
        void solveEs_MUMPS()
        void distributeEs()
        size_t returnElemID_Coordin(double *inLocPtr, size_t locLen)
        void getField_Ep(double *inLocPtr, size_t locLen,
                        COMPLEX128_t *outLocNaturalPtr,size_t outPtrLen)
        void getField_Hp(double *inLocPtr, size_t locLen,
                        COMPLEX128_t *outLocNaturalPtr,size_t outPtrLen)
        void getField_Es(double *inLocPtr, size_t locLen,
                        COMPLEX128_t *outLocNaturalPtr,size_t outPtrLen)
        void getField_Hs(double *inLocPtr, size_t locLen,
                        COMPLEX128_t *outLocNaturalPtr,size_t outPtrLen)
        void getHsField_greenIntgral(double *inTargetLoc, size_t locLen,
                    COMPLEX128_t *outField, size_t outPtrLen,
                    double xIntRange_min, double xIntRange_max,
                    double yIntRange_min, double yIntRange_max,
                    double zIntRange_min, double zIntRange_max)
        void callMPI_finalize()