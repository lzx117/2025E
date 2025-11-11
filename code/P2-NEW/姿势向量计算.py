import pandas as pd
import numpy as np
import os

# ===================== 1) 这里直接用变量赋值输入/输出文件夹 =====================
input_dir  = r"E:\比赛\数学建模(2025)\比赛\E题\excel_data\附件3\姿势调整前"    # 输入：包含多个Excel文件的文件夹
output_dir = r"E:\比赛\数学建模(2025)\比赛\E题\P2_result\姿势调整前"   # 输出：结果Excel保存的文件夹
os.makedirs(output_dir, exist_ok=True)

# --------------------- 工具函数：逐帧位移（第一帧减去0） ---------------------
def per_frame_displacement(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """
    按你的定义计算“姿势变化幅度”（逐帧位移）：
      d_t = sqrt((x_t - x_{t-1})^2 + (y_t - y_{t-1})^2)
    其中第1帧按“减去0”处理，即用 (x_0 - 0, y_0 - 0)
    """
    # 构造前一帧（第一帧的“前一帧”为0）
    x_prev = np.concatenate(([0.0], x[:-1]))
    y_prev = np.concatenate(([0.0], y[:-1]))
    disp = np.sqrt((x - x_prev)**2 + (y - y_prev)**2)
    return disp

# --------------------- 工具函数：逐帧角度 + 角度变化幅度 ---------------------
def angle_between(vec_a: np.ndarray, vec_b: np.ndarray) -> np.ndarray:
    """
    逐帧计算两向量的夹角（单位：度）。
    vec_a, vec_b 形状均为 (n, 2)，分别是每一帧的向量。
    对于零长度向量，角度按0度处理，避免数值问题。
    """
    dot = np.einsum('ij,ij->i', vec_a, vec_b)
    na = np.linalg.norm(vec_a, axis=1)
    nb = np.linalg.norm(vec_b, axis=1)
    denom = na * nb
    # 避免除0：若分母为0，令cos=1（角度=0）
    safe = np.where(denom > 0, dot / denom, 1.0)
    safe = np.clip(safe, -1.0, 1.0)
    ang = np.degrees(np.arccos(safe))
    return ang

def per_frame_angle_change(angle_deg: np.ndarray) -> np.ndarray:
    """
    逐帧的“角度变化幅度”：|θ_t - θ_{t-1}|
    第1帧按“减去0”处理 => 第1帧角度变化幅度 = |θ_0 - 0| = θ_0
    """
    prev = np.concatenate(([0.0], angle_deg[:-1]))
    return np.abs(angle_deg - prev)

# --------------------- 核心：处理单个Excel文件 ---------------------
def compute_features_for_file(input_file: str, output_file: str):
    """
    按你的规格处理单个Excel：
      - 输入：包含关键点坐标的表（列名如 14_X, 14_Y, 26_X, 26_Y ...）
      - 输出：7列 + 最后一行均值
        列：帧数 手部姿势变化幅度 手部姿势角度变化幅度
            脚部姿势变化幅度 脚部姿势角度变化幅度
            躯干姿势变化幅度 躯干姿势角度变化幅度
    """
    df = pd.read_excel(input_file)

    # ===== 帧数列（默认第一列），不改名，直接用 =====
    frame_col = df.columns[0]
    frames = df[frame_col].to_numpy()

    # ===== 需要的关键点坐标（严格按你的编号）=====
    # 手：用点14的位移（变化幅度），角度用 14→12 与 14→16
    # 脚：用点26的位移（变化幅度），角度用 26→24 与 26→28
    # 躯干：用点12的位移（变化幅度），角度用 12→0 与 12→24
    needed = {
        14: ("14_X", "14_Y"),
        12: ("12_X", "12_Y"),
        16: ("16_X", "16_Y"),
        26: ("26_X", "26_Y"),
        24: ("24_X", "24_Y"),
        28: ("28_X", "28_Y"),
        0:  ("0_X",  "0_Y"),
    }
    # 校验列是否存在
    for _, (xc, yc) in needed.items():
        if xc not in df.columns or yc not in df.columns:
            raise ValueError(f"文件 {os.path.basename(input_file)} 缺少列：{xc} 或 {yc}")

    # 取出各点的坐标（ndarray，长度为帧数）
    x14, y14 = df["14_X"].to_numpy(), df["14_Y"].to_numpy()
    x12, y12 = df["12_X"].to_numpy(), df["12_Y"].to_numpy()
    x16, y16 = df["16_X"].to_numpy(), df["16_Y"].to_numpy()
    x26, y26 = df["26_X"].to_numpy(), df["26_Y"].to_numpy()
    x24, y24 = df["24_X"].to_numpy(), df["24_Y"].to_numpy()
    x28, y28 = df["28_X"].to_numpy(), df["28_Y"].to_numpy()
    x0,  y0  = df["0_X"].to_numpy(),  df["0_Y"].to_numpy()

    n = len(frames)

    # ========== A) 三个部位的“姿势变化幅度”（逐帧位移，第一帧减0） ==========
    hand_amp  = per_frame_displacement(x14, y14)  # 手：点14
    foot_amp  = per_frame_displacement(x26, y26)  # 脚：点26
    trunk_amp = per_frame_displacement(x12, y12)  # 躯干：点12

    # ========== B) 三个部位的“姿势角度”（逐帧计算），再求“角度变化幅度” ==========
    # 手部角度：向量 a = 12 - 14，b = 16 - 14
    vec_a_hand = np.column_stack((x12 - x14, y12 - y14))
    vec_b_hand = np.column_stack((x16 - x14, y16 - y14))
    ang_hand   = angle_between(vec_a_hand, vec_b_hand)             # 每帧角度（度）
    hand_dang  = per_frame_angle_change(ang_hand)                   # 角度变化幅度

    # 脚部角度：向量 a = 24 - 26，b = 28 - 26
    vec_a_foot = np.column_stack((x24 - x26, y24 - y26))
    vec_b_foot = np.column_stack((x28 - x26, y28 - y26))
    ang_foot   = angle_between(vec_a_foot, vec_b_foot)
    foot_dang  = per_frame_angle_change(ang_foot)

    # 躯干角度：向量 a = 0 - 12，b = 24 - 12
    vec_a_trunk = np.column_stack((x0 - x12, y0 - y12))
    vec_b_trunk = np.column_stack((x24 - x12, y24 - y12))
    ang_trunk   = angle_between(vec_a_trunk, vec_b_trunk)
    trunk_dang  = per_frame_angle_change(ang_trunk)

    # ========== C) 四舍五入到两位小数（变化幅度与角度均保留两位） ==========
    hand_amp   = np.round(hand_amp,   2)
    foot_amp   = np.round(foot_amp,   2)
    trunk_amp  = np.round(trunk_amp,  2)
    hand_dang  = np.round(hand_dang,  2)
    foot_dang  = np.round(foot_dang,  2)
    trunk_dang = np.round(trunk_dang, 2)

    # ========== D) 组装输出表，列名严格按你的要求 ==========
    out = pd.DataFrame({
        "帧数": frames,
        "手部姿势变化幅度": hand_amp,
        "手部姿势角度变化幅度": hand_dang,
        "脚部姿势变化幅度": foot_amp,
        "脚部姿势角度变化幅度": foot_dang,
        "躯干姿势变化幅度": trunk_amp,
        "躯干姿势角度变化幅度": trunk_dang
    })

    # ========== E) 追加最后一行：每列均值（两位小数），帧数列填“均值” ==========
    mean_vals = np.round(out.iloc[:, 1:].astype(float).mean(axis=0).values, 2)
    out.loc[len(out)] = ["均值"] + list(mean_vals)

    # 保存到Excel（与输入同名）
    out.to_excel(output_file, index=False)

# --------------------- 批量处理整个文件夹 ---------------------
def batch_process(input_dir: str, output_dir: str):
    for fn in os.listdir(input_dir):
        if fn.lower().endswith(('.xlsx', '.xls')):
            in_path  = os.path.join(input_dir, fn)
            out_path = os.path.join(output_dir, fn)
            compute_features_for_file(in_path, out_path)
            print(f"已处理: {fn} -> {out_path}")

# ===================== 主程序入口 =====================
if __name__ == "__main__":
    batch_process(input_dir, output_dir)
