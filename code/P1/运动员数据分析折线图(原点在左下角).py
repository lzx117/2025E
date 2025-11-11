import os
import pandas as pd
import matplotlib.pyplot as plt

# 设置中文显示
plt.rcParams["font.family"] = ["FangSong", "STFangsong", "SimSun"]
plt.rcParams["axes.unicode_minus"] = False  # 正确显示负号

def plot_line(x_data, y_data, title="折线图", x_label="X轴", y_label="Y轴", 
              line_color='blue', line_style='-', marker='o', figsize=(10, 6), save_fig=True, fig_format='png'):
    plt.figure(figsize=figsize)
    plt.plot(x_data, y_data, color=line_color, linestyle=line_style, marker=marker)
    plt.title(title, fontsize=15)
    plt.xlabel(x_label, fontsize=12)
    plt.ylabel(y_label, fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.tight_layout()
    if save_fig:
        # 用title作为文件名，去除特殊字符
        safe_title = "".join(c if c.isalnum() or c in "_-" else "_" for c in title)
        save_dir = os.path.join(os.path.dirname(__file__), '..', 'PIC')
        os.makedirs(save_dir, exist_ok=True)
        save_path = os.path.join(save_dir, f"{safe_title}.{fig_format}")
        plt.savefig(save_path, format=fig_format)
    plt.close()  # 添加这一行关闭图像

def clean_data(df, x_col, y_col):
    """数据清理：去除空值和坐标为0的行"""
    df = df.dropna(subset=[x_col, y_col])
    df = df[(df[x_col] != 0) & (df[y_col] != 0)]
    return df

def calc_velocity(x, y):
    """计算速度"""
    x_v = [x.iloc[i + 1] - x.iloc[i] for i in range(len(x) - 1)]
    y_v = [y.iloc[i + 1] - y.iloc[i] for i in range(len(y) - 1)]
    return x_v, y_v

def calc_acceleration(x_v, y_v):
    """计算加速度"""
    x_a = [x_v[i + 1] - x_v[i] for i in range(len(x_v) - 1)]
    y_a = [y_v[i + 1] - y_v[i] for i in range(len(y_v) - 1)]
    return x_a, y_a

if __name__ == "__main__":
    file_path = '题目文件\E题\附件\附件1\运动者1的跳远位置信息.xlsx'
    df = pd.read_excel(file_path)

    # 修改为实际列名
    for i in range(0, 33):
        lie = str(i)
        x_col = lie + '_X'
        y_col = lie + '_Y'

        df = clean_data(df, x_col, y_col)
        x = df[x_col]
        y = df[y_col]

        # print("总点数:", len(x))
        time = list(range(len(x)))
        
        # plot_line(time, x, title=f"运动者1的第{lie}列X跳远位置信息", x_label="时间", y_label="X坐标")
        # plot_line(time, y, title=f"运动者1的第{lie}列Y跳远位置信息", x_label="时间", y_label="Y坐标")
        
        x_v, y_v = calc_velocity(x, y)
        x_a, y_a = calc_acceleration(x_v, y_v)
        # 该列绘图完成
        
        plt.figure(figsize=(12, 8))
        plt.plot(time, x, label="X位置", color='blue', marker='o')
        plt.plot(time, y, label="Y位置", color='green', marker='o')
        plt.plot(range(len(x_a)), x_a, label="X加速度", color='red', marker='x')
        plt.plot(range(len(y_a)), y_a, label="Y加速度", color='purple', marker='x')
        plt.title(f"运动者1的第{lie}列位置与加速度汇总图")
        plt.xlabel("时间")
        plt.ylabel("数值")
        plt.legend()
        plt.grid(True, linestyle='--', alpha=0.7)
        plt.tight_layout()
        # 保存图片
        save_dir = os.path.join(os.path.dirname(__file__), '..', 'PIC')
        os.makedirs(save_dir, exist_ok=True)
        save_path = os.path.join(save_dir, f"运动者1_第{lie}列_四曲线汇总.png")
        plt.savefig(save_path, format='png')
        plt.close()
        fig, axs = plt.subplots(2, 2, figsize=(14, 10))
    
        print(f"第{lie}列绘图完成.")


    # lie = '32'
    # x_col = lie + '_X'
    # y_col = lie + '_Y'

    # df = clean_data(df, x_col, y_col)
    # x = df[x_col]
    # y = df[y_col]

    # # print("总点数:", len(x))
    # time = list(range(len(x)))
    
    # plot_line(time, x, title=f"运动者1的第{lie}列X跳远位置信息", x_label="时间", y_label="X坐标")
    # plot_line(time, y, title=f"运动者1的第{lie}列Y跳远位置信息", x_label="时间", y_label="Y坐标")

    # # 该列绘图完成
    # print(f"第{lie}列绘图完成.")
    # x_v, y_v = calc_velocity(x, y)
    # x_a, y_a = calc_acceleration(x_v, y_v)

    # # 汇总四条曲线到一张图
    # plt.figure(figsize=(12, 8))
    # plt.plot(time, x, label="X位置", color='blue', marker='o')
    # plt.plot(time, y, label="Y位置", color='green', marker='o')
    # plt.plot(range(len(x_a)), x_a, label="X加速度", color='red', marker='x')
    # plt.plot(range(len(y_a)), y_a, label="Y加速度", color='purple', marker='x')
    # plt.title(f"运动者1的第{lie}列位置与加速度汇总图")
    # plt.xlabel("时间")
    # plt.ylabel("数值")
    # plt.legend()
    # plt.grid(True, linestyle='--', alpha=0.7)
    # plt.tight_layout()
    # # 保存图片
    # save_dir = os.path.join(os.path.dirname(__file__), '..', 'PIC')
    # os.makedirs(save_dir, exist_ok=True)
    # save_path = os.path.join(save_dir, f"运动者1_第{lie}列_四曲线汇总.png")
    # plt.savefig(save_path, format='png')
    # plt.close()
    # fig, axs = plt.subplots(2, 2, figsize=(14, 10))
    