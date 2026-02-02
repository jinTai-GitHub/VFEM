Complex, Symmetric/Unsymmetric, (Un)Assembled

# mumps安装
- 下载 Visual Studio 生成工具（[下载 Visual Studio Tools - 免费安装 Windows、Mac、Linux](https://visualstudio.microsoft.com/zh-hans/downloads/?cid=learn-onpage-download-install-visual-studio-page-cta)）
用于给电脑安装c++编译环境,下载完成后打开只需要点击第一个使用C++的桌面开发就可以了。
- 下载完成后，使用命令行工具来激活环境变量（尽量不要使用windows的设置界面去设置，以后东西太多了也麻烦，参考
[通过命令行使用 Microsoft C++ 工具集 | Microsoft Learn](https://learn.microsoft.com/zh-cn/cpp/build/building-on-the-command-line?view=msvc-170#use-the-developer-tools-in-an-existing-command-window)

![[Pasted image 20250625014848.png|800]]

@2. 下载Intel One API
For native Windows builds, we strongly suggest [Intel oneAPI](https://www.intel.com/content/www/us/en/developer/tools/oneapi/hpc-toolkit-download.html?operatingsystem=linux) using the [Ninja](https://github.com/ninja-build/ninja/releases) build system with CMake.
Intel [oneAPI](https://github.com/scivision/mumps/blob/main/Readme_oneapi.md) (recommended) -- requires oneAPI Base Toolkit and oneAPI HPC Toolkit for LAPACK and ScaLAPACK
- baseTool 安装了这些：![[Pasted image 20250627013715.png |baseTool 安装选项 | 400]]
- HPCTool 安装了这些(其实就多了个fortran和MPI,应该还有多安装了的东西....)：
![[Pasted image 20250627014222.png |HPC 安装选项|400]]
需要安装oneAPI base, oneAPI HPC两个!总计大概12G?
- 启动环境变量，和之前安装VS build tool一样，通过命令行工具来设置环境变量
- 复制一个安装目录下的setvars.bat,命名成自己的，在windows terminal 中启动命令行
```shell
cmd.exe /K "D:\Intel\oneAPI\setvars_mine.bat" && pwsh.exe -nologo
```
- 然后打开这个.bat文件，在最前面设置VSbuild tool的安装路径
运行`setvars.bat`时报错说找不到变量:WARNING: Visual Studio was not found in a standard install location:
在系统变量里新建一个变量`VS2022INSTALLDIR`,值赋值为vs2022的安装路径就行
set "VS2022INSTALLDIR=C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools"
```shell 
##使用 oneApi 命令行环境以获取对应环境变量、可通过以下两种方式
#运行oneAPI 安装路径下的setvars.bat
D:\Intel\oneAPI\setvars.bat# 执行这句话好像没啥用，正常情况下这句话运行第二次会说已经运行过了
如果是 Program Files (x86)路径下，
### 在 PowerShell 中使用调用操作符&
### 在 cmd 中使用call
& "C:\Program Files (x86)\Intel\oneAPI\setvars_jintai_oneAPI.bat"
set "VS2022INSTALLDIR=C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools"
在powershell中设置函数来调用环境
$PROFILE 
notepad $PROFILE #打开powershell配置文件，输入以下内容
function setOneAPI {
    & "C:\Program Files (x86)\Intel\oneAPI\setvars_jintai_oneAPI.bat"
}
#立刻更新加载这个函数
. $PROFILE
#然后就可以powershell中调用这个函数了
```

@找一个自己安装各种库的文件夹，例如C:\dev\Library，powershell打开
```shell
echo 安装GKlib (20260201)...
# 只需要修改这里
$BUILDDIR = "C:/dev/Library"
# 自动派生的路径（无需修改）
$SOURCEDIR = "$BUILDDIR/sources/GKlib"
$BUILDDIR_WIN = "$SOURCEDIR/build"  # 构建目录
$INSTALLDIR = "$BUILDDIR/GKlib"     # 安装目录
# 克隆源代码
git clone https://github.com/KarypisLab/GKlib.git $SOURCEDIR
# 清理并创建构建目录
Remove-Item -Recurse -Force $BUILDDIR_WIN -ErrorAction SilentlyContinue
New-Item -ItemType Directory -Force -Path $BUILDDIR_WIN | Out-Null
Set-Location $BUILDDIR_WIN
# 使用 CMake 配置项目
# 配置（使用变量自动填充路径）
cmake .. -G "Visual Studio 17 2022" -A x64 -DNO_X86=ON -DOPENMP=ON -DCMAKE_INSTALL_PREFIX="$INSTALLDIR" -DCMAKE_C_FLAGS="/I`"$SOURCEDIR/include`" /I`"$SOURCEDIR/include/win32`"" -DCMAKE_C_FLAGS_RELEASE="/O2 /DNDEBUG"
# 使用 MSBuild 编译项目
msbuild .\GKlib.sln /p:Configuration=Release /p:Platform=x64
# 安装项目
cmake -DBUILD_TYPE=Release -P cmake_install.cmake
echo 安装GKlib完成!
```

```shell
echo 安装GKlib (2024年的)...
$BUILDDIR="C:/dev/Library"
mkdir $BUILDDIR/sources
cd $BUILDDIR/sources
git clone https://github.com/KarypisLab/GKlib.git
cd GKlib
notepad "GKlibSystem.cmake" #打开文件，修改内容:大约75行，因为windows编译不能使用-O3,所以加额外的条件，使用/O2 /fp:fast

if(GDB)
  set(GKlib_COPTS "${GKlib_COPTS} -g")
  set(GKlib_COPTIONS "${GKlib_COPTIONS} -Werror")
else()
  if(MSVC)
    # MSVC 专用优化选项
    set(GKlib_COPTS "/O2 /fp:fast")  # 相当于 GCC 的 -O3
  else()
    # 其他编译器的优化选项
    set(GKlib_COPTS "-O3")
  endif()
endif(GDB)
```
继续编译
```shell
mkdir build 
cd build
cmake ..  -G "Visual Studio 17 2022" -A x64 -DNO_X86=ON -DOPENMP=ON -DCMAKE_INSTALL_PREFIX="C:\dev\Library\GKlib" -DCMAKE_C_FLAGS="/I`"C:/dev/Library/sources/GKlib/include`" /I`"C:/dev/Library/sources/GKlib/include/win32`"" -DCMAKE_C_FLAGS_RELEASE="/O2 /DNDEBUG"



msbuild .\GKlib.sln /p:Configuration=Release /p:Platform=x64
# msbuild 和 cmake --build是一致的，选用一个就行
cmake --build . --config Release --parallel

cmake -DBUILD_TYPE=Release -P .\cmake_install.cmake #把文件GKlib目录下的win32/复制移动过去
copy -Recurse $BUILDDIR/sources/GKlib/include/win32 $BUILDDIR/GKlib/include
# -Recurse是递归复制，也可以把 copy -Recurse 替换成move mv ，移动，但是会删除原来的文件
echo 安装GKlib完成
```


```shell
$BUILDDIR="C:/dev/Library"
cd $BUILDDIR/sources
git clone https://github.com/KarypisLab/METIS.git
cd $BUILDDIR/sources/METIS

notepad $BUILDDIR/sources/METIS/programs
其中有一段：这段中有一个m.lib，
foreach(prog gpmetis ndmetis mpmetis m2gmetis graphchk cmpfillin)
  target_link_libraries(${prog} metis GKlib m)
endforeach(prog)
它是Unix的，修改为
# Link with the required libraries
foreach(prog gpmetis ndmetis mpmetis m2gmetis graphchk cmpfillin)
  target_link_libraries(${prog} metis GKlib)
  # 只在非Windows平台链接数学库
  if(UNIX)
    target_link_libraries(${prog} m)
  endif()
endforeach(prog)

notepad $BUILDDIR/sources/METIS/conf/gkbuild.cmake
#在约74行修改为。添加对MSVC的调整
# Add various definitions.
if(GDB)
  set(GK_COPTS "${GK_COPTS} -g")
  set(GK_COPTIONS "${GK_COPTIONS} -Werror")
else()
  if(MSVC)
    # MSVC 专用优化选项
    set(GK_COPTS "/O2 /fp:fast")  # 相当于 GCC 的 -O3
  else()
    # 其他编译器的优化选项
    set(GK_COPTS "-O3")
  endif()
endif(GDB)

#然后编译
./vsgen.bat -DOPENMP=ON METIS_INSTALL=ON -DGKLIB_PATH="$BUILDDIR/GKlib/" -DCMAKE_INSTALL_PREFIX="$BUILDDIR\Metis" 
#找到xinclude/metis.h .把这两句话取消注释并从32修改为64, 大概在33行和43行，并加上#define MACOS False（重要，否则会报错）
#define IDXTYPEWIDTH 64
#define REALTYPEWIDTH 64
#define MACOS False
notepad .\build\xinclude\metis.h
cd .\build\windows
msbuild /p:Configuration=Release /p:Platform=x64 .\METIS.sln

#安装
mkdir $BUILDDIR/METIS/lib
mkdir $BUILDDIR/METIS\include
mkdir $BUILDDIR/METIS\bin
copy -Recurse .\libmetis\Release\metis.lib $BUILDDIR/METIS/lib
copy -Recurse .\programs\Release\*.exe $BUILDDIR/METIS/bin
copy -Recurse ..\xinclude\metis.h  $BUILDDIR/METIS/include
```
parmetis
```shell
$BUILDDIR="C:/dev/Library"
cd $BUILDDIR/sources
git clone https://github.com/KarypisLab/ParMETIS.git
cd ParMETIS
mkdir build 
notepad .\programs\CMakeLists.txt
#和前面一样，改一下math库，并且增加link到mpi库,注意这里要链接4个
target_link_libraries(${prog} parmetis metis GKlib ${MPI_LIBRARIES})
# 只在非Windows平台链接数学库
if(UNIX)
target_link_libraries(${prog} m)
endif()

notepad .\CMakeLists.txt
#打开根目录下的CmakeLists,可以看到最开始有一个注释掉的查询MPI，添加上下面的语句
find_package(MPI)
if(NOT MPI_FOUND)
message(FATAL_ERROR "mpi is not found")
endif()

notepad ./conf/gkbuild.cmake
#和前面一样，修改O3优化
if(MSVC)
# MSVC 专用优化选项
set(GK_COPTS "/O2 /fp:fast")  # 相当于 GCC 的 -O3
else()
# 其他编译器的优化选项
set(GK_COPTS "-O3")
endif()

notepad .\programs\dglpart.c
#代码有错误/programs/dglpart.c line 1149
FILE *nodefps[nparts_per_pe], *edgefps[nparts_per_pe], *statfps[nparts_per_pe];
改为
FILE **nodefps = malloc(nparts_per_pe * sizeof(FILE*));
FILE **edgefps = malloc(nparts_per_pe * sizeof(FILE*));
//函数末尾调整释放内存，在关闭文件后 约1248行，gk_fclose(edgefps[k]);后面两行
//gk_free((void **)&filename, &cand, &newlabel, LTERM); 前面
free(edgefps); edgefps = NULL; 
free(nodefps); nodefps = NULL;
改完后文件末尾是这样的
for (k=0; k<nparts_per_pe; k++) {
	gk_fclose(nodefps[k]);
	gk_fclose(edgefps[k]);
}
free(edgefps); 
free(nodefps); 
edgefps = NULL; 
nodefps = NULL;
gk_free((void **)&filename, &cand, &newlabel, LTERM);

#继续编译
cd build
#编译，指定一下MPI的路径
cmake ..  -G "Visual Studio 17 2022" -A x64 -DOPENMP=ON -DCMAKE_INSTALL_PREFIX="$BUILDDIR/ParMETIS" -DGKLIB_PATH="$BUILDDIR/GKlib" -DMETIS_PATH="$BUILDDIR/METIS" 
#这两行好像不要也行
-DMPI_INCLUDE_PATH="D:/Intel/oneAPI/mpi/latest/include"  -DMPILIBRARIES="D:/Intel/oneAPI/mpi/latest/lib/impi.lib;D:/Intel/oneAPI/mpi/latest/lib/impicxx.lib;D:/Intel/oneAPI/mpi/latest/lib/libmpi_ilp64.lib"
msbuild /p:Configuration=Release /p:Platform=x64 .\ParMETIS.sln
cmake -DBUILD_TYPE=Release -P .\cmake_install.cmake #安装到路径
```

mumps安装
```shell
$BUILDDIR="C:/dev/Library"
cd $BUILDDIR/sources
git clone https://github.com/scivision/mumps.git
cd mumps

notepad .\cmake\FindMETIS.cmake
#在FindMETIS.cmake 中添加
find_library(GKlib_LIBRARY
NAMES GKlib
PATH_SUFFIXES METIS libmetis
DOC "GKlib library"
)
在set(METIS_LIBRARIES ${PARMETIS_LIBRARY} ${METIS_LIBRARY} )
前
然后增加这项目为
set(METIS_LIBRARIES ${PARMETIS_LIBRARY} ${METIS_LIBRARY} ${GKlib_LIBRARY})
应该可以在编译时候链接上GKlib

cmake -G Ninja -B build -DMUMPS_parmetis=yes -DBUILD_SINGLE=yes -DBUILD_DOUBLE=yes -DBUILD_COMPLEX=yes -DBUILD_COMPLEX16=yes -DMUMPS_openmp=yes -DCMAKE_INSTALL_PREFIX="$BUILDDIR\mumps"
cmake --build build 
cd .\build\
cmake -DBUILD_TYPE=Release -P .\cmake_install.cmake\
```


这一步会搜索安装的路径，记得设置到环境变量里面
```shell setenv.bat
set DEV_JINTAI=C:\dev\Library
set MUMPS_ENV_PATH=%DEV_JINTAI%\GKlib\bin;%DEV_JINTAI%\METIS\bin;%DEV_JINTAI%\ParMETIS\bin;
set MUMPS_ENV_INCLUDE=%DEV_JINTAI%\ParMETIS\include;%DEV_JINTAI%\METIS\include;%DEV_JINTAI%\GKlib\include;%DEV_JINTAI%\mumps\5.7.3\include;%DEV_JINTAI%\spdlog\include;
set MUMPS_ENV_LIB=%DEV_JINTAI%\GKlib\lib;%DEV_JINTAI%\METIS\lib;%DEV_JINTAI%\ParMETIS\lib;%DEV_JINTAI%\mumps\5.7.3\lib;%DEV_JINTAI%\spdlog\lib;

set PATH=%PATH%;%MUMPS_ENV_PATH%;
set INCLUDE=%MUMPS_ENV_INCLUDE%;%INCLUDE%;
set LIB=%MUMPS_ENV_LIB%;%LIB%;
set LIBRARY_PATH=%MUMPS_ENV_LIB%;%LIBRARY_PATH%;
set CMAKE_PREFIX_PATH=%MUMPS_ENV_LIB%;%CMAKE_PREFIX_PATH%
set CMAKE_FRAMEWORK_PATH=%MUMPS_ENV_LIB%;%CMAKE_FRAMEWORK_PATH%
set CMAKE_APPBUNDLE_PATH=%MUMPS_ENV_LIB%;%CMAKE_APPBUNDLE_PATH%

chcp 65001>nul
echo :: MUMPS_ENV_ environment initialized ::
goto:eof
```

Eigen3 安装
官网[Eigen](https://eigen.tuxfamily.org/index.php?title=Main_Page#Compiler_support)下载安装包
```shell
$BUILDDIR="C:/dev/Library"
cd $BUILDDIR/sources
下载解压到这里
cd source_dir
mkdir build && cd build
cmake .. -DINCLUDE_INSTALL_DIR="$BUILDDIR/Eigen3"
cmake -DBUILD_TYPE=Release -P .\cmake_install.cmake\

# 这个编译耗时特别就，而且没啥用，不要编译直接安装就行 msbuild /p:Configuration=Release /p:Platform=x64 .\Eigen3.sln
```
spdlog 安装
```shell
$BUILDDIR="C:/dev/Library"
cd $BUILDDIR/sources
git clone https://github.com/gabime/spdlog.git
cd spdlog && mkdir build && cd build
cmake .. -DCMAKE_INSTALL_PREFIX="$BUILDDIR/spdlog" && cmake --build .
msbuild /p:Configuration=Release /p:Platform=x64 .\spdlog.sln
cmake -DBUILD_TYPE=Release -P .\cmake_install.cmake\
```

```shell 
#LBFGSpp。这个没啥用
$BUILDDIR="C:/dev/Library"
cd $BUILDDIR/sources
git clone https://github.com/yixuan/LBFGSpp.git
cd LBFGSpp && mkdir build &&cd build

cmake .. -DCMAKE_INSTALL_PREFIX="$BUILDDIR/LBFGSpp"
cmake -DBUILD_TYPE=Release -P .\cmake_install.cmake

# 这里应该要先安装eigen3
# 使用vs22022可以编译例子,编译没用，不会产生lib文件，直接安装
# msbuild /p:Configuration=Release /p:Platform=x64 .\lbfgspp.sln
# 按照cmake path/to/LBFGSpp 后给出的提示，设置安装路径 # 安装
#记得设置eigen3和LBFGS的环境变量 inlcude, 编写程序时候也可以记得-I他们的路径
```



运行完成`cmake --build build`后,会出现安装的文件，windows在build文件夹里面，需要手动复制.lib文件到./lib文件夹里面, 这个mumps/5.7.3文件夹就是编程需要用到的了
mumps多线程设置：有时候可能在运行时候发现多线程几乎没有提升，可能是因为没有开启多线程的环境，使用了OpenMP进行多线程编程，可以检查OpenMP的环境变量设置OMP_NUM_THREADS，确保它被正确设置以使用预期数量的线程：
```python
# 在python中设置线程数量环境（单次生效）
print(os.getenv('OMP_NUM_THREADS')) #查看当前值
os.environ['OMP_NUM_THREADS']='4' #设置
print(os.getenv('OMP_NUM_THREADS')) #查看当前值

# shell中永久生效：
setx KMP_DUPLICATE_LIB_OK FALSE
# 这里设置了4，mumps求解也设置4，才会有4线程的效果，不然的话二者取其小的那个生效
```

# Eigen3 安装
在Eigen3 官网[Eigen](https://eigen.tuxfamily.org/index.php?title=Main_Page#Compiler_support)下载安装包，然后复制到对应地方建一个eigen3文件夹
建议这样的文件结构：
```
-eigen3
---eigen
---unsupported
---signature_of_eigen3_matrix_library
```
编译的时候带上这个路径
```shell
-I /path/to/eigen3/
#例如 
-I D:/Programs/include/eigen3
```

# intel oneAPI 环境在vscode中的使用
@1. vscode 使用intel oneAPI
设置里搜索Environment Configurator for Intel Software Developer Tools, 其中一项目ONEAPI_ROOT 设置oneAPI 路径：D:\intel\oneAPI，这样以后就能自动搜索到，
@2.启动和关闭，ctrl+shift+P，然后输入intel oneAPI检索，
- Intel oneAPI: Initialize default environment variables
- Intel oneAPI: Clear environment variables
上述两个选项一个是设置环境，一个是删除环境，当前环境状态会在vscode右下角有所显示
@3.可以再设置一个自己的set_vars.bat文件，以提供不同的环境：
设置中，检索Environment Configurator for Intel Software Developer Tools，在SETVARS_CONFIG项目中添加新文件的路径，文件名注意要不一样。
然后启动这个环境就ctrl+shift+P，检索Intel oneAPI: Initialize custom environment variables using SETVARS_CONFIG，然后在选项表中选择就行了

# vscode 中使用intel oneAPI
一般来说我们直接在vscode中编译cpp文件，我们会调用系统的g++，而intel 是icx,2024年起，intel one API已经不包含icc了查阅别的教程时候记得把icc改成icx
oneAPI 中的编译器：`icx, ifort, mpiicx, mpiifort`

please note that Intel® C++ Compiler Classic (icc) is deprecated and was discontinued in the oneAPI 2024.0 release. Intel recommends that customers transition now to using the LLVM-based Intel® oneAPI DPC++/C++ Compiler (icx) for continued Windows* and Linux* support, new language support, new language features, and optimizations. For more information on icx, see the [Intel® oneAPI DPC++/C++ Compiler Developer Guide](https://www.intel.com/content/www/us/en/docs/dpcpp-cpp-compiler/developer-guide-reference/current/overview.html) and Reference and the [Porting Guide for ICC Users to DPCPP or ICX](https://www.intel.com/content/www/us/en/developer/articles/guide/porting-guide-for-icc-users-to-dpcpp-or-icx.html).
```cpp
#include<iostream>
int main(){
    size_t A;
    double B;
    std::cout<<"sizeof(size_t): "<<sizeof(A)<<" Byte"<<std::endl;
    std::cout<<"sizeof(double): "<<sizeof(B)<<" Byte"<<std::endl;
    return 0;
}
```
@1.我们新建一个配置文件 intel oneAPI,以后可以分开两种环境：设置->配置文件->复制，这样改动比较小
@2.设置->配置->新配置
@3.设置，搜索C_cpp.Default.Compiler,点击编辑，然后加上这几句：
```json
"C_Cpp.default.compilerPath": "D:\\Intel\\oneAPI\\compiler\\latest\\bin\\icx.exe",
"C_Cpp.default.cppStandard": "c++20",
"C_Cpp.default.cStandard": "c17",
```
@4.切换到新配置后，需要在运行程序前启动环境设置之后就可以直接运行程序了，但是直接运行会多一堆运行过程调试等信息，包括编译啊什么的
@5.run coder 插件，安装插件后可以指定运行的指令,比较方便,在设置文件里，搜索`code-runner.executorMap`并修改cpp内容:
```json
"cpp": "cd $dir && icx $fileName -o $fileNameWithoutExt && $dir$fileNameWithoutExt",
```


# vscode生成配置文件
为了便与管理项目的测试和运行需要配置三个重要的配置文件
@1.生成配置c_cpp_properties.json： ctrl+shift+P 输入 c++,选择`C/C++: 编辑配置`，就可以看到文件了。这个文件主要用来设置包含头文件的路径，设置 C/C++ 支持的版本号等等

@2.生成配置任务task.json:这个文件主要是用来执行编译操作的，点运行就会执行这里面的配置：
左上角,终端->配置任务，选择编译器就可以了
@3.launch.json：运行 ( run ) 和调试 ( debug ) 的配置文件，可以指定语言环境，指定调试类型等等内容：ctrl+shift+D (或者左边竖列的那个虫)->创建->选择c++(GDB/LLDB),就可以了
配置中常见:
```
${workspaceFolder} - VS Code当前打开工作区文件夹的路径
${file} - 当前打开文件的绝对路径
${fileBasename} - 当前打开文件的名称
${fileBasenameNoExtension} - 当前打开文件的名称，但是不加后缀名
${fileDirname} - 文件所在的文件夹路径
```

# vscode 使用pybind11
pybind11 可以让c++调用python，python调用C++，pybind11是一个header-only的库
@1.下载pybind11：
```shell 
pip install pybind11
```
@2.查询pybind11路径：（python查询包路径）
```shell
pip show pybind11
Summary: Seamless operability between C++11 and Python
Location: d:\programs\miniconda3\lib\site-packages
```
因此 pybind11的include路径就是
```
d:\programs\miniconda3\lib\site-packages\pybind11\include
```
@3.添加pybind11和python到include中`c_cpp_properties.json`
```json
"D:\\programs\\miniconda3\\lib\\site-packages\\pybind11\\include", //pybind11.h
"D:\\Programs\\Miniconda3\\include\\", //python.h
```
@4.D:/Intel/oneAPI/mpi/latest/bin/mpiicc.bat脚本中指定了 -cc=icl, 但是intel oneAPI 新版已经不支持icl， 替换成icx,否则以mpiicc编译时会报错, 修改后mpiicx编译c，mpiicpx编译c++

```shell
mpiicpx -fexceptions -w -Wall -O3 -openmp -ID:\Programs\Miniconda3\Include -ID:\Programs\Miniconda3\lib\site-packages\pybind11\include -ID:\Intel\oneAPI\mpi\latest\include -ID:\programs\miniconda3\lib\site-packages\pybind11\include -ID:\Programs\Miniconda3\include -ID:\Programs\buildLibs\GKlib\include -ID:\Programs\buildLibs\METIS\include -ID:\Programs\buildLibs\ParMETIS\include -ID:\Programs\buildLibs\mumps\5.7.3\include -c E:\Documents\Auther_JintaiPhD\code\VFEM\lib\cSolve.cpp -o E:\Documents\Auther_JintaiPhD\code\VFEM\lib\cSolve.obj && mpiifort -lstdc++ E:\Documents\Auther_JintaiPhD\code\VFEM\lib\cSolve.obj /dll -O3 -link_mpi -ilp64 -openmp -o E:\Documents\Auther_JintaiPhD\code\VFEM\lib\cSolve.pyd D:/Programs/buildLibs/mumps/5.7.3/lib/*.lib D:/Programs/buildLibs/ParMETIS/lib/parmetis.lib D:/Programs/buildLibs/METIS/lib/metis.lib D:/Programs/buildLibs/GKlib/lib/GKlib.lib D:/Programs/Miniconda3/libs/python39.lib D:/Intel/oneAPI/mkl/latest/lib/mkl_scalapack_lp64.lib D:/Intel/oneAPI/mkl/latest/lib/mkl_blacs_intelmpi_lp64.lib D:/Intel/oneAPI/mkl/latest/lib/mkl_intel_lp64.lib D:/Intel/oneAPI/mkl/latest/lib/mkl_intel_thread.lib D:/Intel/oneAPI/mkl/latest/lib/mkl_core.lib
```

# errors
cSolve.dll : fatal error LNK1120: 127 个无法解析的外部命令
估计是什么地方链接没链接上
mumps_common.lib(mumps_io_basic.c.obj) : error LNK2019: 无法解析的外部符号__imp_ferror，函数 mumps_io_do_write_block 中引用了该符号
这应该是没链接上什么东西，`__imp`
检查编译指令，应该有问题，可以


MUMPS 编译程序
```shell
-- Found D:/Intel/oneAPI/mkl/latest/lib/mkl_scalapack_ilp64_dll.lib
-- Found DLL: D:/Intel/oneAPI/mkl/latest/bin/mkl_scalapack_ilp64.2.dll
-- Found D:/Intel/oneAPI/mkl/latest/lib/mkl_cdft_core_dll.lib
-- Found DLL: D:/Intel/oneAPI/mkl/latest/bin/mkl_cdft_core.2.dll
-- Found D:/Intel/oneAPI/mkl/latest/lib/mkl_intel_ilp64_dll.lib
-- Found D:/Intel/oneAPI/mkl/latest/lib/mkl_intel_thread_dll.lib
-- Found DLL: D:/Intel/oneAPI/mkl/latest/bin/mkl_intel_thread.2.dll
-- Found D:/Intel/oneAPI/mkl/latest/lib/mkl_core_dll.lib
-- Found DLL: D:/Intel/oneAPI/mkl/latest/bin/mkl_core.2.dll
-- Found D:/Intel/oneAPI/mkl/latest/lib/mkl_blacs_ilp64_dll.lib
-- Found DLL: D:/Intel/oneAPI/mkl/latest/bin/mkl_blacs_ilp64.2.dll
-- Found D:/Intel/oneAPI/compiler/latest/lib/libiomp5md.lib
```



# eigen3 安装
eigen3本来是只有头文件的，但是LBFGS安装需要eigen3的cmake文件，所以去eigen社区下载编译安装版本的eigen3
按照readme执行就可以了，目的是为了最后得到的share文件中的.cmake文件，来让LBFGS中的cmake可以find_pack到eigen3
```shell
cmake . -DCMAKE_INSTALL_PREFIX=E:\Documents\Auther_JintaiPhD\code\VFEM\src\include\eigen3\lib -DINCLUDE_INSTALL_DIR=E:\Documents\Auther_JintaiPhD\code\VFEM\src\include\eigen3
```

# LBFGS 安装
这个没啥用了，自己实现了
```shell
git clone https://github.com/yixuan/LBFGSpp.git
cd LBFGSpp
mkdir build
cd build
# 这里应该要先安装eigen3
cmake path/to/LBFGSpp
# 使用vs22022可以编译例子
# 按照cmake path/to/LBFGSpp 后给出的提示，设置安装路径 
# 安装
cmake -DBUILD_TYPE=Release -P .\cmake_install.cmake

#记得设置eigen3和LBFGS的环境变量 inlcude, 编写程序时候也可以记得-I他们的路径


mkdir build_dir
cd build_dir
cmake source_dir
cmake . -DCMAKE_INSTALL_PREFIX=yourdirA -DINCLUDE_INSTALL_DIR=yourdirAb
cmake -DBUILD_TYPE=Release -P .\cmake_install.cmake
```


# nlohmann/json 安装
nlohmann/json是一个json库，可以方便的解析json文件，安装方法如下
```shell
$BUILDDIR="C:/dev/Library"
cd $BUILDDIR/sources
git clone https://github.com/nlohmann/json.git
cd json
mkdir build
cd build
cmake .. -DCMAKE_INSTALL_PREFIX="$BUILDDIR/json"
msbuild /p:Configuration=Release /p:Platform=x64 ./nlohmann_json.sln
cmake -DBUILD_TYPE=Release -P ./cmake_install.cmake
```