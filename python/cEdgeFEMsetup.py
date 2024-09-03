#编译得到
from distutils.core import setup, Extension
from Cython.Build import cythonize
import numpy
import eigency
import sys,os
cwdPath = os.path.dirname(__file__)+"/.."
print(cwdPath)
eigen3IncludePath = cwdPath +"/include"
extensions =[
    Extension('cEdgeFEM',#.so文件放在哪儿：当前文件夹Primes.so
    sources=["cEdgeFEM.pyx",],
    language='c++',
    include_dirs=[numpy.get_include(),
                eigen3IncludePath,
                # "D:\\Intel\\oneAPI\\mpi\\latest\\include",
                # "D:\\Programs\\buildLibs\\GKlib\\include",
                # "D:\\Programs\\buildLibs\\METIS\\include",
                # "D:\\Programs\\buildLibs\\ParMETIS\\include",
                # "D:\\Programs\\buildLibs\\mumps\\5.7.3\\include"
                ]+eigency.get_includes(),
    library_dirs=[                
                # "D:\\Programs\\buildLibs\\mumps\\5.7.3\\lib",
                # "D:/Programs/buildLibs/ParMETIS/lib/parmetis.lib",
                # "D:/Programs/buildLibs/METIS/lib/metis.lib",
                # "D:/Programs/buildLibs/GKlib/lib/GKlib.lib",
                # "D:/Intel/oneAPI/mkl/latest/lib/mkl_scalapack_lp64.lib",
                # "D:/Intel/oneAPI/mkl/latest/lib/mkl_blacs_intelmpi_lp64.lib",
                # "D:/Intel/oneAPI/mkl/latest/lib/mkl_intel_lp64.lib",
                # "D:/Intel/oneAPI/mkl/latest/lib/mkl_intel_thread.lib",
                # "D:/Intel/oneAPI/mkl/latest/lib/mkl_core.lib"
                ],
    libraries=[
                # "parmetis","metis", "GKlib", "m",
                # "mkl_scalapack_lp64","mkl_blacs_intelmpi_lp64",
                # "mkl_intel_lp64","mkl_intel_thread","mkl_core",
                ],
    extra_compile_args=["/EHsc"],
    extra_link_args=[])
    ]
setup(
    name="cEdgeFEM",
    version="0.0.0",
    ext_modules = cythonize(extensions,
                annotate = False),
    packages=["cEdgeFEM"],
    )
#run in terminal
#clear&& python cEdgeFEMsetup.py build_ext --inplace && rm -rf build 
#or
#run buildPyd.bat