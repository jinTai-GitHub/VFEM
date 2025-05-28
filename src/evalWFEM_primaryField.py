import empymod
import numpy as np
import pandas as pd
from argparse import ArgumentParser

if __name__ == "__main__":
    # python .\evalWFEM_primaryField.py -locFile E:\code_jintai\VFEM\tests\outs\WFEM\primaryFields_write.csv -freq 64 128 -depth 0 100 500 -res 1e20 100 10 100 -src 1 1 1 1 0 0 1 -src 2 2 2 0 1 0 1 -src 3 3 3 0 0 1 1
    print("Evaluating primary field of WFEM model...")
    parser = ArgumentParser(description="Evaluate primary field of WFEM model")
    parser.add_argument("-locFile",nargs=1, type=str, help="接受点位置信息的csv文件路径")
    parser.add_argument('-out', type=str, help='输出结果的csv文件路径')
    parser.add_argument('-freq', type=float, nargs='+', help='频率参数')
    parser.add_argument("-depth", type=float, nargs='+', help="层状模型深度参数")
    parser.add_argument('-res', type=float, nargs='+', help='层状模型电阻率参数')
    parser.add_argument('-src', nargs=7, action='append', metavar=('srcx', 'srcy', 'srcz', 'dirx', 'diry', 'dirz', 'mom'), help='指定源点坐标和相关参数，格式为 srcx srcy srcz dre1x dre1y dre1z mom')#每7个值聚合为一个列表
    args = parser.parse_args()
    # 读取层状模型参数
    depth = args.depth
    res = args.res
    if (len(depth)+1) != len(res):
        raise ValueError("深度参数和电阻率参数的长度必须相同")
    # 读取频率参数
    freq = args.freq
    print(f"频率参数: {freq}")
    print(f"层状模型深度: {depth}")
    print(f"层状模型电阻率: {res}")
    # 读取源点参数
    srcNum = len(args.src) if args.src else 0
    srcLocs = np.zeros((srcNum, 3), dtype=float)  # 初始化源点数组
    srcDirs = np.zeros((srcNum, 3), dtype=float)  # 初始化源点方向数组
    srcMoms = np.zeros(srcNum, dtype=float)  # 初始化源点强度数组
    if args.src:
        print(f"总共有 {len(args.src)} 个源点。")
        for i, src in enumerate(args.src, 1):
            print(f"源点 {i}: 坐标 ({src[0]}, {src[1]}, {src[2]}), 方向 ({src[3]}, {src[4]}, {src[5]}), 强度 {src[6]}")
            srcLocs[i-1] = src[:3]
            srcDirs[i-1] = src[3:6]
            srcMoms[i-1] = src[6]
    else:
        print("没有提供任何源点。")
    readFilePath = args.locFile[0] if args.locFile else None
    if not readFilePath:
        raise ValueError("请提供接收点位置信息的CSV文件路径")
    data = pd.read_csv(readFilePath)
    locs = data[['EdgeCenterX', 'EdgeCenterY', 'EdgeCenterZ']].values
    dirs = data[['EdgeDirX', 'EdgeDirY', 'EdgeDirZ']].values
    print(f"locs.shape: {locs.shape}, dirs.shape: {dirs.shape}")
    print(f"locs.type: {type(locs)}, dirs.type: {type(dirs)}")
    # 计算电磁场
    inpdat = {
        'src': [0, 0, zsrc],
        'rec': [recx, 0, zrec],
        'res': res,
        'depth': depth,
        'freqtime': 1,
        'aniso': aniso,
        'ab': ab,
        'verb': verb
    }