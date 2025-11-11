import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from scipy.optimize import curve_fit
from scipy import signal
import seaborn as sns
from matplotlib import rcParams
import os

# 设置中文字体
rcParams['font.sans-serif'] = ['SimHei']
rcParams['axes.unicode_minus'] = False

class LongJumpAnalyzer:
    """跳远动作分析器"""
    
    def __init__(self):
        # 人体体段质量系数定义
        self.body_segment_coefficients = {
            'head_neck': {'indices': list(range(0, 11)), 'coefficient': 0.081},
            'chest_abdomen': {'indices': [11, 12], 'coefficient': 0.355},
            'left_upper_arm': {'indices': [14], 'coefficient': 0.028},
            'right_upper_arm': {'indices': [13], 'coefficient': 0.028},
            'left_forearm': {'indices': [16], 'coefficient': 0.016},
            'right_forearm': {'indices': [15], 'coefficient': 0.016},
            'left_hand': {'indices': [18, 20, 22], 'coefficient': 0.006},
            'right_hand': {'indices': [17, 19, 21], 'coefficient': 0.006},
            'pelvis': {'indices': [23, 24], 'coefficient': 0.142},
            'left_thigh': {'indices': [25], 'coefficient': 0.1},
            'right_thigh': {'indices': [26], 'coefficient': 0.1},
            'left_shank': {'indices': [27], 'coefficient': 0.0465},
            'right_shank': {'indices': [28], 'coefficient': 0.0465},
            'left_foot': {'indices': [29, 31], 'coefficient': 0.0145},
            'right_foot': {'indices': [30, 32], 'coefficient': 0.0145}
        }
        
        self.df_cleaned = None
        self.center_of_gravity = None
        self.takeoff_frame = None
        self.landing_frame = None
        self.flight_trajectory = None
        self.pixel_to_meter_ratio = None
        
    def preprocess_data(self, file_path, frame_column='帧号'):
        """
        数据预处理：异常数据处理和平滑处理
        """
        print("=== 开始数据预处理 ===")
        
        # 1. 读取数据
        df = pd.read_excel(file_path)
        print(f"原始数据: {df.shape}")
        
        # 2. 识别帧号列和数据列
        if frame_column not in df.columns:
            frame_column = df.columns[0]
        
        numeric_columns = df.select_dtypes(include=[np.number]).columns
        data_columns = [col for col in numeric_columns if col != frame_column]
        
        # 3. 异常数据处理
        print("处理异常数据...")
        
        # 3.1 移除包含0或NaN的行
        mask = True
        for col in data_columns:
            mask = mask & (df[col] != 0) & (df[col].notna())
        
        df_cleaned = df[mask].copy()
        print(f"移除异常值后: {df_cleaned.shape[0]} 行")
        
        # 3.2 使用相邻值填充剩余异常值
        for col in data_columns:
            # 使用线性插值填充
            df_cleaned[col] = df_cleaned[col].interpolate(method='linear')
            
        # 4. 重新调整帧号
        df_cleaned.reset_index(drop=True, inplace=True)
        df_cleaned[frame_column] = range(len(df_cleaned))
        
        # 5. 数据平滑处理
        print("进行数据平滑处理...")
        for col in data_columns:
            data = df_cleaned[col].values
            # 使用Savitzky-Golay滤波进行平滑
            if len(data) >= 5:
                smoothed = signal.savgol_filter(data, window_length=5, polyorder=2)
                df_cleaned[col] = smoothed
        
        self.df_cleaned = df_cleaned
        self.frame_column = frame_column
        self.data_columns = data_columns
        
        print(f"数据预处理完成！最终数据: {df_cleaned.shape}")
        return df_cleaned
    
    def calculate_center_of_gravity(self):
        """
        计算重心在每一帧中的像素位置
        """
        print("=== 计算重心位置 ===")
        
        if self.df_cleaned is None:
            raise ValueError("请先进行数据预处理")
        
        frames = len(self.df_cleaned)
        center_of_gravity = []
        
        for frame_idx in range(frames):
            total_weighted_x = 0
            total_weighted_y = 0
            total_coefficient = 0
            
            # 遍历每个体段
            for segment_name, segment_info in self.body_segment_coefficients.items():
                segment_x = 0
                segment_y = 0
                valid_points = 0
                
                # 计算该体段的重心位置
                for point_idx in segment_info['indices']:
                    x_col = f"{point_idx}_X"
                    y_col = f"{point_idx}_Y"
                    
                    if x_col in self.data_columns and y_col in self.data_columns:
                        x_val = self.df_cleaned.iloc[frame_idx][x_col]
                        y_val = self.df_cleaned.iloc[frame_idx][y_col]
                        
                        segment_x += x_val
                        segment_y += y_val
                        valid_points += 1
                
                # 如果该体段有有效点，计算加权重心
                if valid_points > 0:
                    segment_x /= valid_points
                    segment_y /= valid_points
                    
                    coefficient = segment_info['coefficient']
                    total_weighted_x += segment_x * coefficient
                    total_weighted_y += segment_y * coefficient
                    total_coefficient += coefficient
            
            # 计算整体重心
            if total_coefficient > 0:
                cog_x = total_weighted_x / total_coefficient
                cog_y = total_weighted_y / total_coefficient
                center_of_gravity.append([cog_x, cog_y])
            else:
                center_of_gravity.append([np.nan, np.nan])
        
        self.center_of_gravity = np.array(center_of_gravity)
        print(f"重心计算完成！共 {len(center_of_gravity)} 帧")
        
        return self.center_of_gravity
    
    def analyze_motion_phases(self):
        """
        聚类分析重心的运动图像，确定起跳和落地时刻
        """
        print("=== 分析运动阶段 ===")
        
        if self.center_of_gravity is None:
            raise ValueError("请先计算重心位置")
        
        # 1. 计算重心的垂直速度和加速度
        cog_y = self.center_of_gravity[:, 1]
        
        # 垂直速度（一阶差分）
        velocity_y = np.gradient(cog_y)
        
        # 垂直加速度（二阶差分）
        acceleration_y = np.gradient(velocity_y)
        
        # 2. 使用聚类分析识别运动阶段
        # 特征：垂直位置、垂直速度、垂直加速度
        features = np.column_stack([cog_y, velocity_y, acceleration_y])
        
        # 标准化特征
        scaler = StandardScaler()
        features_scaled = scaler.fit_transform(features)
        
        # K-means聚类（3个阶段：准备、滞空、落地）
        kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
        clusters = kmeans.fit_predict(features_scaled)
        
        # 3. 确定起跳和落地时刻
        # 通过分析垂直速度的变化来确定关键时刻
        
        # 起跳时刻：垂直速度从负变正的时刻
        takeoff_candidates = []
        for i in range(1, len(velocity_y)-1):
            if velocity_y[i-1] <= 0 and velocity_y[i] > 0:
                takeoff_candidates.append(i)
        
        # 落地时刻：垂直速度从正变负的时刻
        landing_candidates = []
        for i in range(1, len(velocity_y)-1):
            if velocity_y[i-1] >= 0 and velocity_y[i] < 0:
                landing_candidates.append(i)
        
        # 选择最显著的起跳和落地时刻
        if takeoff_candidates:
            self.takeoff_frame = takeoff_candidates[0]
        else:
            self.takeoff_frame = np.argmax(velocity_y[:len(velocity_y)//2])
            
        if landing_candidates:
            self.landing_frame = landing_candidates[-1]
        else:
            self.landing_frame = len(velocity_y) - 1 - np.argmax(velocity_y[len(velocity_y)//2:][::-1])
        
        print(f"起跳帧: {self.takeoff_frame}")
        print(f"落地帧: {self.landing_frame}")
        print(f"滞空帧数: {self.landing_frame - self.takeoff_frame}")
        
        # 保存运动阶段信息
        self.motion_analysis = {
            'velocity_y': velocity_y,
            'acceleration_y': acceleration_y,
            'clusters': clusters,
            'takeoff_frame': self.takeoff_frame,
            'landing_frame': self.landing_frame
        }
        
        return self.motion_analysis
    
    def fit_flight_trajectory(self, degree=2):
        """
        多项式拟合滞空期间的重心轨迹
        """
        print("=== 拟合滞空轨迹 ===")
        
        if self.takeoff_frame is None or self.landing_frame is None:
            raise ValueError("请先分析运动阶段")
        
        # 提取滞空期间的重心轨迹
        flight_frames = range(self.takeoff_frame, self.landing_frame + 1)
        flight_cog = self.center_of_gravity[flight_frames]
        
        flight_x = flight_cog[:, 0]
        flight_y = flight_cog[:, 1]
        flight_t = np.array(flight_frames)
        
        # 多项式拟合 (选择2次多项式的原因：抛物运动)
        print(f"使用 {degree} 次多项式拟合轨迹")
        print("选择2次多项式的原因：")
        print("1. 物理原理：在忽略空气阻力的情况下，抛物运动的轨迹是抛物线")
        print("2. 数学简洁：2次多项式能够很好地描述重力作用下的运动轨迹")
        print("3. 拟合稳定：相比高次多项式，2次多项式不易过拟合")
        
        # X方向拟合（时间-水平位置）
        x_coeffs = np.polyfit(flight_t, flight_x, degree)
        x_poly = np.poly1d(x_coeffs)
        
        # Y方向拟合（时间-垂直位置）
        y_coeffs = np.polyfit(flight_t, flight_y, degree)
        y_poly = np.poly1d(y_coeffs)
        
        # 计算拟合优度
        x_fitted = x_poly(flight_t)
        y_fitted = y_poly(flight_t)
        
        x_r2 = 1 - np.sum((flight_x - x_fitted) ** 2) / np.sum((flight_x - np.mean(flight_x)) ** 2)
        y_r2 = 1 - np.sum((flight_y - y_fitted) ** 2) / np.sum((flight_y - np.mean(flight_y)) ** 2)
        
        print(f"X方向拟合优度 R²: {x_r2:.4f}")
        print(f"Y方向拟合优度 R²: {y_r2:.4f}")
        
        # 抛物线方程（X-Y关系）
        # 从参数方程消除时间参数得到轨迹方程
        try:
            # 简化处理：使用X-Y直接拟合抛物线
            xy_coeffs = np.polyfit(flight_x, flight_y, degree)
            xy_poly = np.poly1d(xy_coeffs)
            
            print(f"\n抛物线轨迹方程: y = {xy_coeffs[0]:.6f}x² + {xy_coeffs[1]:.6f}x + {xy_coeffs[2]:.6f}")
            
        except:
            xy_poly = None
            print("无法拟合X-Y抛物线方程")
        
        self.flight_trajectory = {
            'frames': flight_frames,
            'x_data': flight_x,
            'y_data': flight_y,
            't_data': flight_t,
            'x_coeffs': x_coeffs,
            'y_coeffs': y_coeffs,
            'x_poly': x_poly,
            'y_poly': y_poly,
            'xy_poly': xy_poly,
            'x_r2': x_r2,
            'y_r2': y_r2
        }
        
        return self.flight_trajectory
    
    def calculate_jump_distance(self, toe_point_idx=29, heel_point_idx=30, actual_distance_m=None):
        """
        分析脚尖起跳前的位置与脚后跟落地时的位置，计算跳远成绩
        """
        print("=== 计算跳远成绩 ===")
        
        if self.takeoff_frame is None or self.landing_frame is None:
            raise ValueError("请先分析运动阶段")
        
        # 获取脚尖起跳前的位置（起跳帧前几帧的脚尖位置）
        toe_x_col = f"{toe_point_idx}_X"
        heel_x_col = f"{heel_point_idx}_X"
        
        if toe_x_col not in self.data_columns or heel_x_col not in self.data_columns:
            print(f"警告：找不到脚尖({toe_x_col})或脚跟({heel_x_col})数据列")
            return None
        
        # 起跳位置（脚尖）
        takeoff_x = self.df_cleaned.iloc[self.takeoff_frame][toe_x_col]
        
        # 落地位置（脚跟）
        landing_x = self.df_cleaned.iloc[self.landing_frame][heel_x_col]
        
        # 像素距离
        pixel_distance = abs(landing_x - takeoff_x)
        
        print(f"起跳位置 (脚尖): {takeoff_x:.2f} 像素")
        print(f"落地位置 (脚跟): {landing_x:.2f} 像素")
        print(f"像素距离: {pixel_distance:.2f} 像素")
        
        # 如果提供了实际距离，计算像素尺标
        if actual_distance_m is not None:
            self.pixel_to_meter_ratio = actual_distance_m / pixel_distance
            calculated_distance = pixel_distance * self.pixel_to_meter_ratio
            
            print(f"实际跳远成绩: {actual_distance_m:.2f} 米")
            print(f"像素尺标: 1 像素 = {self.pixel_to_meter_ratio:.6f} 米")
            print(f"计算距离: {calculated_distance:.2f} 米")
            print(f"误差: {abs(calculated_distance - actual_distance_m):.4f} 米")
        else:
            calculated_distance = pixel_distance
            print("未提供实际距离，结果以像素为单位")
        
        self.jump_analysis = {
            'takeoff_x': takeoff_x,
            'landing_x': landing_x,
            'pixel_distance': pixel_distance,
            'calculated_distance': calculated_distance,
            'pixel_to_meter_ratio': self.pixel_to_meter_ratio
        }
        
        return self.jump_analysis
    
    
    def visualize_analysis(self, save_plots=True):
        """
        可视化分析结果
        """
        print("=== 生成可视化图表 ===")
        
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        fig.suptitle('跳远动作分析结果', fontsize=16, fontweight='bold')
        
        # 1. 重心轨迹图
        ax1 = axes[0, 0]
        if self.center_of_gravity is not None:
            ax1.plot(self.center_of_gravity[:, 0], self.center_of_gravity[:, 1], 'b-', alpha=0.7)
            ax1.scatter(self.center_of_gravity[self.takeoff_frame, 0], 
                       self.center_of_gravity[self.takeoff_frame, 1], 
                       color='green', s=100, label='起跳点', zorder=5)
            ax1.scatter(self.center_of_gravity[self.landing_frame, 0], 
                       self.center_of_gravity[self.landing_frame, 1], 
                       color='red', s=100, label='落地点', zorder=5)
            ax1.set_xlabel('水平位置 (像素)')
            ax1.set_ylabel('垂直位置 (像素)')
            ax1.set_title('重心轨迹')
            ax1.legend()
            ax1.grid(True, alpha=0.3)
        
        # 2. 滞空轨迹拟合
        ax2 = axes[0, 1]
        if self.flight_trajectory is not None:
            traj = self.flight_trajectory
            ax2.scatter(traj['x_data'], traj['y_data'], color='blue', alpha=0.7, label='实际轨迹')
            
            # 拟合曲线
            x_smooth = np.linspace(min(traj['x_data']), max(traj['x_data']), 100)
            if traj['xy_poly'] is not None:
                y_smooth = traj['xy_poly'](x_smooth)
                ax2.plot(x_smooth, y_smooth, 'r-', linewidth=2, label='拟合抛物线')
            
            ax2.set_xlabel('水平位置 (像素)')
            ax2.set_ylabel('垂直位置 (像素)')
            ax2.set_title('滞空轨迹拟合')
            ax2.legend()
            ax2.grid(True, alpha=0.3)
        
        # 3. 垂直速度变化
        ax3 = axes[0, 2]
        if hasattr(self, 'motion_analysis'):
            frames = range(len(self.motion_analysis['velocity_y']))
            ax3.plot(frames, self.motion_analysis['velocity_y'], 'b-', alpha=0.7)
            ax3.axvline(x=self.takeoff_frame, color='green', linestyle='--', label='起跳')
            ax3.axvline(x=self.landing_frame, color='red', linestyle='--', label='落地')
            ax3.set_xlabel('帧数')
            ax3.set_ylabel('垂直速度 (像素/帧)')
            ax3.set_title('垂直速度变化')
            ax3.legend()
            ax3.grid(True, alpha=0.3)
        
        # 4. 运动阶段聚类
        ax4 = axes[1, 0]
        if hasattr(self, 'motion_analysis'):
            clusters = self.motion_analysis['clusters']
            frames = range(len(clusters))
            scatter = ax4.scatter(frames, self.center_of_gravity[:, 1], c=clusters, cmap='viridis', alpha=0.7)
            ax4.set_xlabel('帧数')
            ax4.set_ylabel('垂直位置 (像素)')
            ax4.set_title('运动阶段聚类')
            plt.colorbar(scatter, ax=ax4)
            ax4.grid(True, alpha=0.3)
        
        # 5. 体段重心分布
        ax5 = axes[1, 1]
        segment_names = list(self.body_segment_coefficients.keys())
        coefficients = [info['coefficient'] for info in self.body_segment_coefficients.values()]
        
        ax5.barh(segment_names, coefficients, color='skyblue', alpha=0.7)
        ax5.set_xlabel('质量系数')
        ax5.set_title('人体体段质量系数分布')
        ax5.grid(True, alpha=0.3)
        
        # 6. 跳远成绩分析
        ax6 = axes[1, 2]
        if hasattr(self, 'jump_analysis'):
            positions = ['起跳位置', '落地位置']
            x_positions = [self.jump_analysis['takeoff_x'], self.jump_analysis['landing_x']]
            
            bars = ax6.bar(positions, x_positions, color=['green', 'red'], alpha=0.7)
            ax6.set_ylabel('水平位置 (像素)')
            ax6.set_title(f'跳远成绩: {self.jump_analysis["pixel_distance"]:.2f} 像素')
            
            # 添加数值标签
            for bar, value in zip(bars, x_positions):
                height = bar.get_height()
                ax6.text(bar.get_x() + bar.get_width()/2., height + 1,
                        f'{value:.1f}', ha='center', va='bottom')
            
            ax6.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_plots:
            plt.savefig('跳远分析结果.png', dpi=300, bbox_inches='tight')
            print("图表已保存为 '跳远分析结果.png'")
        
        plt.show()
    
    def generate_report(self):
        """
        生成分析报告
        """
        print("\n" + "="*60)
        print("                跳远动作分析报告")
        print("="*60)
        
        if self.df_cleaned is not None:
            print(f"数据概况:")
            print(f"  - 总帧数: {len(self.df_cleaned)}")
            print(f"  - 数据点数: {len(self.data_columns)}")
        
        if hasattr(self, 'motion_analysis'):
            print(f"\n运动阶段分析:")
            print(f"  - 起跳帧: {self.takeoff_frame}")
            print(f"  - 落地帧: {self.landing_frame}")
            print(f"  - 滞空时长: {self.landing_frame - self.takeoff_frame} 帧")
        
        if self.flight_trajectory is not None:
            print(f"\n轨迹拟合结果:")
            print(f"  - X方向拟合优度 R²: {self.flight_trajectory['x_r2']:.4f}")
            print(f"  - Y方向拟合优度 R²: {self.flight_trajectory['y_r2']:.4f}")
            
            if self.flight_trajectory['xy_poly'] is not None:
                coeffs = self.flight_trajectory['xy_poly'].coefficients
                print(f"  - 抛物线方程: y = {coeffs[0]:.6f}x² + {coeffs[1]:.6f}x + {coeffs[2]:.6f}")
        
        if hasattr(self, 'jump_analysis'):
            print(f"\n跳远成绩:")
            print(f"  - 像素距离: {self.jump_analysis['pixel_distance']:.2f} 像素")
            if self.pixel_to_meter_ratio is not None:
                print(f"  - 实际距离: {self.jump_analysis['calculated_distance']:.2f} 米")
                print(f"  - 像素尺标: 1像素 = {self.pixel_to_meter_ratio:.6f}米")
        
        print("="*60)
    
    


# 折线图绘制程序
def plot_line_x(x_data, y_data, title="折线图", x_label="X轴", y_label="Y轴", 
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

def plot_line_y(x_data, y_data, title="折线图", x_label="X轴", y_label="Y轴", 
                line_color='red', line_style='-', marker='o', figsize=(10, 6), save_fig=True, fig_format='png'):
    plt.figure(figsize=figsize)
    plt.plot(x_data, y_data, color=line_color, linestyle=line_style, marker=marker)
    plt.title(title, fontsize=15)
    plt.xlabel(x_label, fontsize=12)
    plt.ylabel(y_label, fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.gca().invert_yaxis()  # 关键：y轴反向，原点在左上角
    plt.tight_layout()
    if save_fig:
        safe_title = "".join(c if c.isalnum() or c in "_-" else "_" for c in title)
        save_dir = os.path.join(os.path.dirname(__file__), '..', 'PIC')
        os.makedirs(save_dir, exist_ok=True)
        save_path = os.path.join(save_dir, f"{safe_title}.{fig_format}")
        plt.savefig(save_path, format=fig_format)
    plt.close()

# 主程序使用示例
def main():
    """
    主程序
    """
    # 创建分析器实例
    analyzer = LongJumpAnalyzer()
    
    # 1. 数据预处理
    file_path = "excel_data\\附件1\\清理后的运动者1的跳远位置信息.xlsx"  # Excel数据文件路径
    df_cleaned = analyzer.preprocess_data(file_path)
    
    # 2. 计算重心
    center_of_gravity = analyzer.calculate_center_of_gravity()
    # # 可视化重心轨迹
    # x = center_of_gravity[:, 0]
    # y = center_of_gravity[:, 1]

    # plot_line_x(range(len(x)), x, title="重心X坐标变化", x_label="帧号", y_label="X坐标 (像素)", line_color='blue')
    # plot_line_y(range(len(y)), y, title="重心Y坐标变化", x_label="帧号", y_label="Y坐标 (像素)", line_color='red')
    
    # 3. 分析运动阶段（自动识别起跳、落地帧）
    motion_analysis = analyzer.analyze_motion_phases()
    
    # 4. 拟合滞空轨迹
    flight_trajectory = analyzer.fit_flight_trajectory(degree=2)  # degree=2表示二次多项式拟合
    
    # 5. 计算跳远成绩
    jump_analysis = analyzer.calculate_jump_distance(
        toe_point_idx=29,   # 起跳时脚尖的点编号（根据数据列命名规则）
        heel_point_idx=31,  # 落地时脚跟的点编号（根据数据列命名规则）
        actual_distance_m=1.58  # 实际跳远成绩（米），用于像素与实际距离的换算。可根据实际情况调整
    )

if __name__ == "__main__":
    main()

