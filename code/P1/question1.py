import pandas as pd
import numpy as np
from scipy.signal import savgol_filter
from scipy.interpolate import CubicSpline
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt

# 数据导入接口
def load_keypoint_data(file_path):
    """
    导入Excel格式的关键点坐标数据
    参数:
        file_path (str): Excel文件路径
    返回:
        pandas.DataFrame: 包含帧号和33个关键点的X、Y坐标
    """
    try:
        data = pd.read_excel(file_path)
        expected_columns = ['帧号'] + [f'{i}_X' for i in range(33)] + [f'{i}_Y' for i in range(33)]
        if not all(col in data.columns for col in expected_columns):
            raise ValueError("Excel文件缺少必要的关键点坐标列")
        return data
    except Exception as e:
        print(f"数据导入错误: {e}")
        return None

# 数据预处理
def preprocess_data(data, window_size=7, polyorder=2):
    """
    数据预处理：平滑处理和缺失值填补
    参数:
        data (pandas.DataFrame): 原始关键点数据
        window_size (int): Savitzky-Golay滤波窗口大小
        polyorder (int): Savitzky-Golay滤波多项式阶数
    返回:
        pandas.DataFrame: 平滑和填补后的数据
    """
    smoothed_data = data.copy()
    
    # Savitzky-Golay滤波平滑（参考论文3.2.1）
    for col in data.columns[1:]:  # 跳过帧号
        smoothed_data[col] = savgol_filter(data[col], window_size, polyorder, mode='nearest')
    
    # 三次样条插值填补缺失值
    for col in smoothed_data.columns[1:]:
        mask = smoothed_data[col].isna()
        if mask.any():
            x = smoothed_data.index[~mask]
            y = smoothed_data[col][~mask]
            cs = CubicSpline(x, y)
            smoothed_data[col][mask] = cs(smoothed_data.index[mask])
    
    return smoothed_data

# 关键点聚类选择
def select_keypoints(data, n_clusters=5, frame_rate=30):
    """
    使用K-means聚类选择对运动状态敏感的关键点，优先选择下肢关键点
    参数:
        data (pandas.DataFrame): 关键点坐标数据
        n_clusters (int): 聚类数量
        frame_rate (int): 视频帧率
    返回:
        list: 选定的关键点索引
    """
    # 提取轨迹特征：Y坐标标准差、速度、加速度
    features = []
    for i in range(33):
        x = data[f'{i}_X'].values
        y = data[f'{i}_Y'].values
        v_y = np.diff(y) / (1/frame_rate)
        a_y = np.diff(v_y) / (1/frame_rate) if len(v_y) > 1 else np.zeros_like(v_y)
        # 特征：Y坐标标准差、速度均值、加速度标准差
        feature = [np.std(y), np.mean(np.abs(v_y)), np.std(a_y) if len(a_y) > 0 else 0]
        features.append(feature)
    
    # K-means聚类
    kmeans = KMeans(n_clusters=n_clusters, random_state=0)
    labels = kmeans.fit_predict(features)
    
    # 优先选择下肢关键点（假设20-32为髋、膝、踝、脚）
    selected_keypoints = []
    lower_body_points = list(range(20, 33))
    for i in lower_body_points:
        selected_keypoints.append(i)
    # 补充其他关键点（基于聚类结果）
    for i in range(20):
        if len(selected_keypoints) < n_clusters and labels[i] in np.unique(labels):
            selected_keypoints.append(i)
    
    return selected_keypoints[:n_clusters]

# 数学模型1：重心估算
def calculate_center_of_mass(data, selected_keypoints, mass_ratios=None):
    """
    计算每帧的重心坐标
    数学模型：x_c = sum(m_i * x_i) / sum(m_i), y_c = sum(m_i * y_i) / sum(m_i)
    参数:
        data (pandas.DataFrame): 关键点坐标数据
        selected_keypoints (list): 选定的关键点索引
        mass_ratios (dict): 关键点质量分布，默认为均匀分布
    返回:
        tuple: (com_x, com_y) 重心X、Y坐标序列
    """
    if mass_ratios is None:
        mass_ratios = {i: 1/len(selected_keypoints) for i in selected_keypoints}
    
    frames = data['帧号']
    com_x, com_y = [], []
    total_mass = sum(mass_ratios.values())
    
    for frame in frames:
        frame_data = data[data['帧号'] == frame]
        x_c, y_c = 0, 0
        for i in selected_keypoints:
            mass = mass_ratios[i]
            x_c += mass * frame_data[f'{i}_X'].values[0]
            y_c += mass * frame_data[f'{i}_Y'].values[0]
        com_x.append(x_c / total_mass)
        com_y.append(y_c / total_mass)
    
    return np.array(com_x), np.array(com_y)

# 数学模型2：改进的起跳和落地时刻检测
def detect_takeoff_landing(com_y, frame_rate=30, initial_height_threshold=10, velocity_threshold=0.1):
    """
    检测起跳和落地时刻（改进版）
    数学模型：v_y(t) = (y(t+Δt) - y(t)) / Δt，a_y(t) = (v_y(t+Δt) - v_y(t)) / Δt
    起跳：v_y从负到正且a_y达到峰值，落地：y接近初始高度且v_y从正到负
    参数:
        com_y (numpy.ndarray): 重心Y坐标序列
        frame_rate (int): 视频帧率（默认30fps）
        initial_height_threshold (float): 落地高度阈值
        velocity_threshold (float): 速度变化阈值
    返回:
        tuple: (takeoff_frame, landing_frame) 起跳和落地帧号
    """
    dt = 1 / frame_rate
    # 平滑Y坐标
    window_length = min(7, len(com_y) // 2 * 2 + 1)  # 确保窗口长度为奇数且不超过数据长度
    com_y_smooth = savgol_filter(com_y, window_length=window_length, polyorder=2, mode='nearest')
    v_y = np.diff(com_y_smooth) / dt  # 速度
    a_y = np.diff(v_y) / dt if len(v_y) > 1 else np.zeros_like(v_y)  # 加速度
    
    # 起跳：速度从负到正且加速度峰值
    takeoff_candidates = np.where((v_y[:-1] < -velocity_threshold) & (v_y[1:] > velocity_threshold))[0]
    if len(takeoff_candidates) == 0:
        print("无法检测起跳点")
        return None, None
    # 选择加速度最大的候选点
    takeoff_idx = takeoff_candidates[np.argmax(a_y[takeoff_candidates])] if len(takeoff_candidates) > 0 else None
    takeoff_frame = takeoff_idx + 1 if takeoff_idx is not None else None
    
    # 落地：Y坐标接近初始高度且速度从正到负
    if takeoff_frame is not None:
        initial_y = com_y_smooth[0]
        # 确保v_y长度与com_y_smooth一致
        v_y_padded = np.pad(v_y, (0, len(com_y_smooth) - len(v_y)), mode='edge')
        landing_candidates = np.where(
            (com_y_smooth[takeoff_frame:] < initial_y + initial_height_threshold) & 
            (com_y_smooth[takeoff_frame:] > initial_y - initial_height_threshold) & 
            (v_y_padded[takeoff_frame:-1] > velocity_threshold) & 
            (v_y_padded[takeoff_frame+1:len(v_y_padded)-1] < -velocity_threshold)
        )[0]
        landing_frame = landing_candidates[0] + takeoff_frame if len(landing_candidates) > 0 else None
    else:
        landing_frame = None
    
    # 额外验证：确保落地帧在起跳帧之后
    if landing_frame is not None and landing_frame <= takeoff_frame:
        print("落地帧早于或等于起跳帧，检测失败")
        return takeoff_frame, None
    
    return takeoff_frame, landing_frame

# 数学模型3：滞空阶段运动过程描述
def describe_airborne_phase(data, com_x, com_y, takeoff_frame, landing_frame, selected_keypoints, frame_rate=30):
    """
    描述滞空阶段的运动过程
    数学模型：y(t) = y_0 + v_y0 * t - 0.5 * g * t^2, x(t) = x_0 + v_x0 * t
    参数:
        data (pandas.DataFrame): 关键点坐标数据
        com_x, com_y (numpy.ndarray): 重心X、Y坐标序列
        takeoff_frame, landing_frame (int): 起跳和落地帧号
        selected_keypoints (list): 选定的关键点索引
        frame_rate (int): 视频帧率
    返回:
        dict: 包含初速度、滞空时间、轨迹描述等
    """
    if takeoff_frame is None or landing_frame is None or takeoff_frame >= landing_frame:
        return {"error": "无法确定起跳或落地时刻"}
    
    # 滞空阶段数据
    t_air = (landing_frame - takeoff_frame) / frame_rate
    x_air = com_x[takeoff_frame:landing_frame+1]
    y_air = com_y[takeoff_frame:landing_frame+1]
    
    # 拟合抛物线运动
    t = np.linspace(0, t_air, len(x_air))
    g = 9.8
    v_x0 = (x_air[-1] - x_air[0]) / t_air if t_air > 0 else 0  # X方向初速度
    v_y0 = (y_air[-1] - y_air[0] + 0.5 * g * t_air**2) / t_air if t_air > 0 else 0  # Y方向初速度
    
    # 关键点轨迹分析（示例：髋关节，优先选择关键点20）
    hip_keypoint = 20 if 20 in selected_keypoints else selected_keypoints[0]
    hip_x = data[f'{hip_keypoint}_X'][takeoff_frame:landing_frame+1]
    hip_y = data[f'{hip_keypoint}_Y'][takeoff_frame:landing_frame+1]
    hip_angle = np.arctan2(hip_y - com_y[takeoff_frame:landing_frame+1], 
                           hip_x - com_x[takeoff_frame:landing_frame+1])
    
    return {
        "takeoff_frame": takeoff_frame,
        "landing_frame": landing_frame,
        "airborne_time": t_air,
        "initial_velocity_x": v_x0,
        "initial_velocity_y": v_y0,
        "com_trajectory": (x_air, y_air),
        "hip_angle_mean": np.mean(hip_angle) * 180 / np.pi  # 转换为度
    }

# 主函数
def main():
    # 数据导入
    athlete1_data = load_keypoint_data("E:\比赛\数学建模(2025)\比赛\E题\附件\附件1\运动者1的跳远位置信息.xlsx")
    athlete2_data = load_keypoint_data("E:\比赛\数学建模(2025)\比赛\E题\附件\附件1\运动者2的跳远位置信息.xlsx")
    
    if athlete1_data is None or athlete2_data is None:
        return
    
    # 数据预处理
    athlete1_smooth = preprocess_data(athlete1_data)
    athlete2_smooth = preprocess_data(athlete2_data)
    
    # 关键点选择
    selected_keypoints1 = select_keypoints(athlete1_smooth, n_clusters=5)
    selected_keypoints2 = select_keypoints(athlete2_smooth, n_clusters=5)
    print(f"运动者1选定关键点: {selected_keypoints1}")
    print(f"运动者2选定关键点: {selected_keypoints2}")
    
    # 计算重心
    com_x1, com_y1 = calculate_center_of_mass(athlete1_smooth, selected_keypoints1)
    com_x2, com_y2 = calculate_center_of_mass(athlete2_smooth, selected_keypoints2)
    
    # 检测起跳和落地
    takeoff1, landing1 = detect_takeoff_landing(com_y1)
    takeoff2, landing2 = detect_takeoff_landing(com_y2)
    
    # 描述滞
    # 描述滞空阶段
    result1 = describe_airborne_phase(athlete1_smooth, com_x1, com_y1, takeoff1, landing1, selected_keypoints1)
    result2 = describe_airborne_phase(athlete2_smooth, com_x2, com_y2, takeoff2, landing2, selected_keypoints2)
    
    # 输出结果
    print("运动者1结果：")
    print(f"起跳帧: {result1.get('takeoff_frame')}, 落地帧: {result1.get('landing_frame')}")
    print(f"滞空时间: {result1.get('airborne_time', 0):.2f}秒")
    print(f"初速度 (vx, vy): ({result1.get('initial_velocity_x', 0):.2f}, {result1.get('initial_velocity_y', 0):.2f}) m/s")
    print(f"髋关节平均角度: {result1.get('hip_angle_mean', 0):.2f}度")
    
    print("\n运动者2结果：")
    print(f"起跳帧: {result2.get('takeoff_frame')}, 落地帧: {result2.get('landing_frame')}")
    print(f"滞空时间: {result2.get('airborne_time', 0):.2f}秒")
    print(f"初速度 (vx, vy): ({result2.get('initial_velocity_x', 0):.2f}, {result2.get('initial_velocity_y', 0):.2f}) m/s")
    print(f"髋关节平均角度: {result2.get('hip_angle_mean', 0):.2f}度")
    
    # 可视化重心轨迹
    plt.figure(figsize=(10, 6))
    plt.plot(com_x1, com_y1, label="运动者1 重心轨迹")
    plt.plot(com_x2, com_y2, label="运动者2 重心轨迹")
    if takeoff1 is not None and landing1 is not None:
        plt.scatter(com_x1[takeoff1], com_y1[takeoff1], c='r', label="运动者1 起跳")
        plt.scatter(com_x1[landing1], com_y1[landing1], c='b', label="运动者1 落地")
    if takeoff2 is not None and landing2 is not None:
        plt.scatter(com_x2[takeoff2], com_y2[takeoff2], c='g', label="运动者2 起跳")
        plt.scatter(com_x2[landing2], com_y2[landing2], c='m', label="运动者2 落地")
    plt.xlabel("X坐标 (像素)")
    plt.ylabel("Y坐标 (像素)")
    plt.legend()
    plt.title("重心轨迹")
    plt.show()

if __name__ == "__main__":
    main()
