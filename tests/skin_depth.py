import math

def skin_depth(rho, freq, mu_r=1):
    """
    计算趋肤深度
    rho: 电阻率 (Ω·m)
    f: 频率 (Hz)
    mu_r: 相对磁导率 (通常为1)
    返回: 趋肤深度 (m)
    """
    return 503.3 * math.sqrt(rho / (freq * mu_r))

if __name__ == "__main__":
    # 示例：电阻率为100 Ω·m，频率为1000 Hz时的趋肤深度
    depth = skin_depth(rho=100, freq=500)
    print(f"趋肤深度: {depth:.2f} 米")
    car_cost = 295.9/2
    plane_cost = 1449
    room_cost = 477.92
    rice_cost = 117/2
    total  = car_cost + plane_cost + room_cost + rice_cost
    print(f"总成本: {total} 元")