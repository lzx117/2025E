import pandas as pd
import matplotlib.pyplot as plt

# 设置中文显示
plt.rcParams["font.family"] = ["FangSong", "STFangsong", "SimSun"]
plt.rcParams["axes.unicode_minus"] = False  # 正确显示负号

def calc_velocity(arr):
    """计算速度：后一帧减前一帧"""
    return [arr[i+1] - arr[i] for i in range(len(arr)-1)]

def plot_velocity(velocity, title="速度随帧数变化图", x_label="帧数", y_label="速度", color='blue'):
    plt.figure(figsize=(10, 6))
    plt.plot(range(1, len(velocity)+1), velocity, marker='o', color=color)
    plt.title(title, fontsize=15)
    plt.xlabel(x_label, fontsize=12)
    plt.ylabel(y_label, fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.show()

def find_large_velocity_changes(velocity, threshold=10):
    """
    查找速度变化大于指定阈值的帧数范围
    返回：[(帧号, 速度变化值), ...]
    """
    result = []
    for i, v in enumerate(velocity):
        if abs(v) > threshold:
            result.append((i+1, v))  # i+1表示对应的帧号（从第2帧开始）
    return result

def main(file_path, col_name):
    # 读取数据
    df = pd.read_excel(file_path)
    data = df[col_name].values

    # 计算速度
    velocity = calc_velocity(data)

    # 检查速度变化大于10的帧
    large_changes = find_large_velocity_changes(velocity, threshold=10)
    if large_changes:
        print("速度变化大于10的帧及其速度变化值：")
        for frame, v in large_changes:
            print(f"帧 {frame}，速度变化：{v}")
    else:
        print("没有速度变化大于10的帧。")

    # 绘图
    plot_velocity(
        velocity,
        title=f"{col_name} 速度随帧数变化图",
        x_label="帧数",
        y_label="速度"
    )

if __name__ == "__main__":
    file_path = "excel_data/附件1/清理后的运动者1的跳远位置信息.xlsx"
    col_name = "27_X"

    # 读取数据
    df = pd.read_excel(file_path)
    data = df[col_name].values

    # 计算速度
    velocity = calc_velocity(data)

    # 检查速度变化大于10的帧
    large_changes = find_large_velocity_changes(velocity, threshold=10)
    if large_changes:
        print("速度变化大于10的帧及其速度变化值：")
        for frame, v in large_changes:
            print(f"帧 {frame}，速度变化：{v}")
    else:
        print("没有速度变化大于10的帧。")

    # 绘图
    plot_velocity(
        velocity,
        title=f"{col_name} 速度随帧数变化图",
        x_label="帧数",
        y_label="速度"
    )