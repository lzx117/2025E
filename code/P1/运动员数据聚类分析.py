import pandas as pd
import matplotlib.pyplot as plt
import os
from sklearn.cluster import KMeans
import numpy as np

# 设置matplotlib支持中文
plt.rcParams["font.family"] = ["FangSong", "STFangsong", "SimSun"]
plt.rcParams["axes.unicode_minus"] = False  # 正确显示负号

def clean_data(df, x_col, y_col):
    """数据清理：去除空值和坐标为0的行"""
    df = df.dropna(subset=[x_col, y_col])
    df = df[(df[x_col] != 0) & (df[y_col] != 0)]
    return df

def plot_xy(frames, x, y, title, save_dir):
    """只绘制x的折线图并保存"""
    plt.figure(figsize=(10, 6))
    plt.plot(frames, x, label='X坐标', color='blue', marker='o')
    plt.xlabel('帧数')
    plt.ylabel('坐标值')
    plt.title(title)
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.tight_layout()
    os.makedirs(save_dir, exist_ok=True)
    safe_title = "".join(c if c.isalnum() or c in "_-" else "_" for c in title)
    save_path = os.path.join(save_dir, f"{safe_title}.png")
    plt.savefig(save_path, format='png')
    plt.close()

def plot_line(x_data, y_data, title="折线图", x_label="X轴", y_label="Y轴", 
              line_color='blue', line_style='-', marker='o', figsize=(10, 6)):
    """
    绘制折线图
    
    参数:
        x_data: X轴数据
        y_data: Y轴数据
        title: 图表标题
        x_label: X轴标签
        y_label: Y轴标签
        line_color: 线条颜色
        line_style: 线条样式
        marker: 数据点标记样式
        figsize: 图表大小
    """
    plt.figure(figsize=figsize)
    plt.plot(x_data, y_data, color=line_color, linestyle=line_style, marker=marker)
    plt.title(title, fontsize=15)
    plt.xlabel(x_label, fontsize=12)
    plt.ylabel(y_label, fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.show()

def cluster_and_plot(x, y, frames, n_clusters, title, save_dir):
    """对(X, Y)坐标进行聚类分析，并绘制聚类结果（只显示X坐标随帧数变化的聚类）"""
    data = np.column_stack((x, y))
    kmeans = KMeans(n_clusters=n_clusters, random_state=0, n_init=10)
    labels = kmeans.fit_predict(data)

    plt.figure(figsize=(10, 6))
    colors = plt.cm.get_cmap('tab10', n_clusters)
    for i in range(n_clusters):
        idx = labels == i
        plt.plot(frames[idx], x[idx], marker='o', linestyle='-', color=colors(i), label=f'聚类{i+1}')
    plt.xlabel('帧数')
    plt.ylabel('X坐标')
    plt.title(title + f'（KMeans聚类，k={n_clusters}）')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.tight_layout()
    os.makedirs(save_dir, exist_ok=True)
    safe_title = "".join(c if c.isalnum() or c in "_-" else "_" for c in title + f'_KMeans{kmeans.n_clusters}')
    save_path = os.path.join(save_dir, f"{safe_title}.png")
    plt.savefig(save_path, format='png')
    plt.close()

def main():
    file_path = '题目文件\E题\附件\附件1\运动者1的跳远位置信息.xlsx'
    x_col = '28_X'
    y_col = '28_Y'
    save_dir = os.path.join(os.path.dirname(__file__), '..', 'PIC')
    title = '第28点每帧X和Y坐标折线图'

    df = pd.read_excel(file_path)
    df = clean_data(df, x_col, y_col)
    x = df[x_col].reset_index(drop=True)
    y = df[y_col].reset_index(drop=True)
    frames = np.arange(len(x))

    plot_xy(frames, x, y, title, save_dir)

    # 聚类分析并绘图
    n_clusters = 4  # 可根据实际情况调整聚类数
    cluster_and_plot(x.values, y.values, frames, n_clusters, title, save_dir)

if __name__ == "__main__":
    main()