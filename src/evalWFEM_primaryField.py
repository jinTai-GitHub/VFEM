import empymod
import numpy as np
import pandas as pd
from argparse import ArgumentParser
import multiprocessing

def eval_WFEM_field(recs, depth, res, anistropy, freqs, srcs, srcMoms):
    """
    计算WFEM模型的电磁场
    :param recs: 接收点位置 each row is a point [x, y, z, azimuth, dip] 
    :param depth: 层状模型深度参数
    :param res: 层状模型电阻率参数
    :param anistropy: 各向异性参数
    :param freqs: 频率参数
    :param srcs: 源点位置
    :param srcMoms: 源点强度
    :return: 电磁场结果
    """
    EFieldout = np.zeros((len(recs), len(freqs)), dtype=np.complex128)  # 初始化电磁场输出数组
    for i, freq in enumerate(freqs):
        for idLoc, rec in enumerate(recs):
            EField_srcs = np.zeros(len(srcs), dtype=np.complex128)  # 初始化电磁场数组
            for idSrc, src in enumerate(srcs):
                mom_src = srcMoms[idSrc]
                inpdat = {
                    'src': src,
                    'rec': rec,
                    'res': res,
                    'depth': depth,
                    'freqtime': freq,
                    'aniso': anistropy,
                    'verb': 0,
                    'msrc': False,
                    'mrec': False,
                    'strength': mom_src
                }
                EField_srcs[idSrc] = empymod.bipole(**inpdat)
            EFieldout[idLoc, i] = np.sum(EField_srcs, axis=0)  # 计算总电磁场
    return EFieldout

def eval_WFEM_field_wrapper(args):
    return eval_WFEM_field(*args)

if __name__ == "__main__":
    # python .\evalWFEM_primaryField.py -locFile E:\code_jintai\VFEM\tests\outs\WFEM\primaryFields_write.csv -freq 64 128 -depth 0 100 500 -res 1e20 100 10 100 -src -500 500 -2000 -2000 0 0 1
    print("Evaluating primary field of WFEM model...")
    parser = ArgumentParser(description="Evaluate primary field of WFEM model")
    parser.add_argument("-locFile",nargs=1, type=str, help="接受点位置信息的csv文件路径")
    parser.add_argument('-out', type=str, help='输出结果的csv文件路径')
    parser.add_argument('-freq', type=float, nargs='+', help='频率参数')
    parser.add_argument("-depth", type=float, nargs='+', help="层状模型深度参数")
    parser.add_argument('-res', type=float, nargs='+', help='层状模型电阻率参数')
    parser.add_argument('-src', type=float, nargs=7, action='append', metavar=('srcx0', 'srcx1', 'srcy0', 'srcy1', 'srcz0', 'srcz1', 'strength'), help='优先长导线源点参数, mom=0 会归一化 源到1m & 1A')#每7个值聚合为一个列表
    args = parser.parse_args()
    # 读取层状模型参数
    depth = args.depth
    res = args.res
    anistropy = np.ones(len(res), dtype=float)  # 假设各向异性参数为1
    if (len(depth)+1) != len(res):
        raise ValueError("深度参数和电阻率参数的长度必须相同")
    # 读取频率参数
    freqs = args.freq
    print(f"频率参数: {freqs}")
    print(f"层状模型深度: {depth}")
    print(f"层状模型电阻率: {res}")
    # 读取源点参数
    srcNum = len(args.src) if args.src else 0
    srcs = np.zeros((srcNum, 6), dtype=float)  # 初始化源点数组
    srcMoms = np.zeros(srcNum, dtype=float)  # 初始化源点强度数组
    if args.src:
        for i, src in enumerate(args.src, 1):
            print(f"源点 {i}/{srcNum}: srcx0={src[0]}, srcx1={src[1]}, srcy0={src[2]}, srcy1={src[3]}, srcz0={src[4]}, srcz1={src[5]}, strength={src[6]}")
            srcs[i-1, :6] = src[:6]
            srcMoms[i-1] = src[6]
    else:
        print("没有提供任何源点。")
    readFilePath = args.locFile[0] if args.locFile else None
    if not readFilePath:
        raise ValueError("请提供接收点位置信息的CSV文件路径")
    outFilePath = args.out
    if not outFilePath:
        outFilePath = readFilePath.replace('.csv', '_read.csv')
    print(f"outFilePath: {outFilePath}")
    data = pd.read_csv(readFilePath)
    recLocs = data[['EdgeCenterX', 'EdgeCenterY', 'EdgeCenterZ']].values
    recDirs = data[['EdgeDirX', 'EdgeDirY', 'EdgeDirZ']].values
    # rec = [x, y, z, azimuth, dip]
    # azimuth (°): horizontal deviation from x-axis, anti-clockwise.
    # +/-dip (°): vertical deviation from xy-plane down/up-wards.
    azimuths = np.arctan2(recDirs[:, 1], recDirs[:, 0]) * 180 / np.pi  # 转换为度
    dips = np.arctan2(recDirs[:, 2], np.sqrt(recDirs[:, 0]**2 + recDirs[:, 1]**2)) * 180 / np.pi  # 转换为度
    # 将接收点转换为 [x, y, z, azimuth, dip] 格式
    recs = np.hstack((recLocs, azimuths[:, np.newaxis], dips[:, np.newaxis]))
    print(f"locs.shape: {recLocs.shape}, dirs.shape: {recDirs.shape}, recs.shape: {recs.shape}")
    #保存结果到CSV文件
    headers = ['EdgeCenterX', 'EdgeCenterY', 'EdgeCenterZ', 'EdgeDirX', 'EdgeDirY', 'EdgeDirZ']
    headersAdd =[]
    for freq in freqs:
        headersAdd.append(f'real{freq:.0f}')
        headersAdd.append(f'imag{freq:.0f}')
    outHeaders = headers + headersAdd
    # 计算电磁场
    EField =  np.ones((recLocs.shape[0], len(freqs)), dtype=np.complex128)  # 初始化电场数组
    num_process = 60
    chunk_size = EField.shape[0] // num_process
    # # 创建参数列表
    args_list = []
    for start in range(0, EField.shape[0], chunk_size):
        end = min(start + chunk_size, EField.shape[0])
        recs_chunk = recs[start:end]
        args_list.append((recs_chunk, depth, res, anistropy, freqs, srcs, srcMoms))
    with multiprocessing.Pool(processes=num_process) as pool:
        # 使用多进程计算每个接收点的电磁场
        results = pool.map(eval_WFEM_field_wrapper, args_list)
    # 将结果合并到EField数组中
    for i, result in enumerate(results):
        start = i * chunk_size
        end = start + result.shape[0]
        EField[start:end, :] = result
    # 将结果保存到CSV文件
    EField_out = np.zeros((recLocs.shape[0], len(freqs)*2), dtype=np.float64)
    for i, freq in enumerate(freqs):
        EField_out[:, i*2] = np.real(EField[:, i])
        EField_out[:, i*2+1] = np.imag(EField[:, i])
    outData = np.hstack((recLocs, recDirs, EField_out))
    outDf = pd.DataFrame(outData, columns=outHeaders)
    outDf.to_csv(outFilePath, index=False)
    print(f"电磁场计算完成，结果已保存到 {outFilePath}")

    # python E:\code_jintai\VFEM\src\evalWFEM_primaryField.py -locFile E:\code_jintai\VFEM\tests\outs\WFEM\primaryFields_LayerMod01_write.csv -freq 1.0 -depth 0 1000 1500 -res 1e20 100 10 100 -src -500 500 -3000 -3000 0 0 1