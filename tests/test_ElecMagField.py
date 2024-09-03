import sys,os
sys.path.append(os.path.dirname(__file__)+'/..')
import ctypes
# 加载 .pyd 文件
# library = ctypes.CDLL("E:\Documents\Auther_JintaiPhD\code\VFEM\include\ElecMagField\ElecMagField.cp39-win_amd64.dll")
# print(dir(library))# 列出库中的符号
sys.path.append(os.path.dirname(__file__)+'/../include/ElecMagField/')
import ElecMagField as cpriField

import numpy as np

sourceArr = np.array([0,0,-30], dtype=np.double)
AimArr = np.array([7.5,0,-30], dtype=np.double)


cyEp= cpriField.elecField_VMD_dirZ(sourceArr,AimArr,1e-6,1.0, 1.0,1e4)
cyHp= cpriField.magField_VMD_dirZ(sourceArr,AimArr,1e-6,1.0, 1.0,1e4)

print("finished:")
print(f"     cyEp:{cyEp[1]}")
print(f"     cyHp:{cyHp[2]}")
# cyEp:(-2.480397254832685e-10-0.0001117012096978789j)
# cyEp:(-2.480397254832685e-10-0.00011170120969787889j) linux
# cyHp:(-0.00018862784910807578-4.188430818922421e-10j)
# cyHp:(-0.00018862784910807578-4.18843081892295e-10j) linux