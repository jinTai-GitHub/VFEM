from distutils.core import setup, Extension
from matplotlib.pyplot import annotate
from Cython.Build import cythonize
import numpy
import eigency
# print(eigency.get_includes())
setup(ext_modules = cythonize(Extension(
    'ElecMagField',#.so文件放在哪儿：当前文件夹Primes.so
    sources=['ElecMagField.pyx'],
    language='c',
    include_dirs=[numpy.get_include(),
                "/usr/include/eigen3/", ]+eigency.get_includes(),
    library_dirs=[],
    libraries=[],
    extra_compile_args=[],
    extra_link_args=[]),
    annotate = False))
#run in terminal
#clear && python ElecMagField_setup.py build_ext --inplace && rm -rf build && rm -rf *.c *.cpp
#clear && python ElecMagField_setup.py build_ext --inplace