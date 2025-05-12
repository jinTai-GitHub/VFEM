import empymod
import numpy as np
import time
import sys

Sloc = np.array([0., 0., 0.],dtype=np.double)
sDir = np.array([0., 0., 1.],dtype=np.double)
ReceLoc = np.array([128., 127., 128.],dtype=np.double)

Ex = empymod.loop(np.array([Sloc[0], Sloc[1], Sloc[2], 0, 90]),
                    np.array([ReceLoc[0], ReceLoc[1], ReceLoc[2], 0, 0]),
                    depth=[], res=1e9, freqtime=1e4, mrec=False, verb=0)
Ey = empymod.loop(np.array([Sloc[0], Sloc[1], Sloc[2], 0, 90]),
                    np.array([ReceLoc[0], ReceLoc[1], ReceLoc[2], 90, 0]),
                    depth=[], res=1e9, freqtime=1e4, mrec=False, verb=0)
Ez = empymod.loop(np.array([Sloc[0], Sloc[1], Sloc[2], 0, 90]),
                    np.array([ReceLoc[0], ReceLoc[1], ReceLoc[2], 0, 90]),
                    depth=[], res=1e9, freqtime=1e4, mrec=False, verb=0)
print(f"Exyz:{Ex},{Ey},{Ez}")