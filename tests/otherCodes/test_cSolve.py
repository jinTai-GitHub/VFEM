import numpy as np
from scipy import sparse as sp
import sys,os
sys.path.append(os.path.dirname(__file__)+'/../src/lib')
import cSolve as MUMPS_solver

MatSize = 1000
rhsData = (np.random.rand(MatSize)+1.0j*np.random.rand(MatSize)).flatten()
spMat = sp.rand(MatSize, MatSize, density=0.01, format='coo', dtype=np.complex128, random_state=1)


triplet__cols = spMat.col.astype(dtype=np.int64)
triplet__rows = spMat.row.astype(dtype=np.int64)
triplet_elemsReal = np.real(spMat.data).astype(dtype=np.double)
triplet_elemsImag = np.imag(spMat.data).astype(dtype=np.double)
rhs_elemsReal =np.imag(rhsData.data).astype(dtype=np.double)
rhs_elemsImag =np.imag(rhsData.data).astype(dtype=np.double)

aaaaa = triplet__rows[0]
bbbb = rhs_elemsReal[0]
print(sys.getsizeof(aaaaa))
print(sys.getsizeof(bbbb))

print(f"rowID:{triplet__rows[-1]}")
print(f"colID:{triplet__cols[-2]}")
print(sys.getsizeof(bbbb))

print(rhs_elemsReal[-1])
MUMPS_solver.cSolve(triplet__rows, triplet__cols,
                            triplet_elemsReal,triplet_elemsImag,
                            rhs_elemsReal,rhs_elemsImag)
print("=== finished")
xData = np.zeros(np.shape(rhs_elemsImag), dtype=np.complex128)
xData= rhs_elemsReal+1.0j*rhs_elemsImag
print("AAAAAAAAAAAA")


# mpiicpx --stdlib=c++11 -fexceptions -w --shared -Wall -O3 -openmp $(python -m pybind11 --includes) -ID:/Programs/Miniconda3/include -ID:\Programs\buildLibs\mumps\5.7.3\include -ID:\Programs\buildLibs\mumps\5.7.3\src -c cSolve.cpp -o cSolve.obj  && mpiifort -lstdc++ cSolve.obj /dll cSolve -O3 -link_mpi -ilp64 -openmp --shared D:/Programs/buildLibs/mumps/5.7.3/lib/zmumps.lib D:/Programs/buildLibs/mumps/5.7.3/lib/mumps_common.lib D:/Programs/buildLibs/mumps/5.7.3/lib/pord.lib  D:/Programs/Miniconda3/libs/python39.lib D:/Intel/oneAPI/mkl/latest/lib/mkl_scalapack_lp64.lib D:/Intel/oneAPI/mkl/latest/lib/mkl_blacs_intelmpi_lp64.lib D:/Intel/oneAPI/mkl/latest/lib/mkl_intel_lp64.lib D:/Intel/oneAPI/mkl/latest/lib/mkl_intel_thread.lib D:/Intel/oneAPI/mkl/latest/lib/mkl_core.lib D:/Programs/buildLibs/mumps/5.7.3/lib/pord.lib D:/Programs/buildLibs/ParMETIS/lib/parmetis.lib D:/Programs/buildLibs/METIS/lib/metis.lib D:/Programs/buildLibs/GKlib/lib/GKlib.lib && ren cSolve.dll cSolve.pyd