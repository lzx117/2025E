import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from scipy.optimize import curve_fit
from scipy import signal
from scipy.signal import savgol_filter
import seaborn as sns
from matplotlib import rcParams
import warnings
warnings.filterwarnings('ignore')

# 设置中文字体
rcParams['font.sans-serif'] = ['SimHei']
rcParams['axes.unicode_minus'] = False

class LongJumpAnalyzer:
    """跳远动作分析器 - 基于X方向突变检测"""
    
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
        简化的数据预处理：保留原始数据完整性
        """
        print("=== 简化数据预处理（保留完整数据）===")
        
        # 1. 读取数据
        df = pd.read_excel(file_path)
        print(f"原始数据: {df.shape}")
        
        # 2. 识别帧号列和数据列
        if frame_column not in df.columns:
            frame_column = df.columns[0]
        
        numeric_columns = df.select_dtypes(include=[np.number]).columns
        data_columns = [col for col in numeric_columns if col != frame_column]
        
        # 3. 只进行基本的缺失值处理，不删除任何行
        df_cleaned = df.copy()
        
        # 用前后值填充NaN，保留0值
        for col in data_columns:
            df_cleaned[col] = df_cleaned[col].interpolate(method='linear')
            df_cleaned[col] = df_cleaned[col].fillna(method='ffill').fillna(method='bfill')
        
        # 4. 确保帧号连续
        df_cleaned.reset_index(drop=True, inplace=True)
        df_cleaned[frame_column] = range(len(df_cleaned))
        
        self.df_cleaned = df_cleaned
        self.frame_column = frame_column
        self.data_columns = data_columns
        
        print(f"数据预处理完成！数据形状: {df_cleaned.shape}")
        print("注意：保留了所有原始数据，包括0值")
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
                        
                        # 只要不是NaN就使用（包括0值）
                        if not np.isnan(x_val) and not np.isnan(y_val):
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
        
        print("前5帧重心位置示例:", self.center_of_gravity[:5])
        return self.center_of_gravity
    
    def analyze_motion_phases_x_based(self, max_frames=200):
        """
        基于重心X方向突变的精确运动阶段分析
        """
        print("=== 基于X方向突变的运动阶段分析 ===")
        
        if self.center_of_gravity is None:
            raise ValueError("请先计算重心位置")
        
        # 1. 限制分析帧数
        total_frames = len(self.center_of_gravity)
        analysis_frames = min(max_frames, total_frames)
        
        print(f"总帧数: {total_frames}, 分析帧数: {analysis_frames}")
        
        # 提取分析范围内的重心数据
        cog_x = self.center_of_gravity[:analysis_frames, 0]
        cog_y = self.center_of_gravity[:analysis_frames, 1]
        frames = np.arange(analysis_frames)
        
        # 2. 轻微平滑以减少噪声，但保持突变特征
        window_size = 3
        if len(cog_x) >= window_size:
            cog_x_smooth = savgol_filter(cog_x, window_length=window_size, polyorder=1)
            cog_y_smooth = savgol_filter(cog_y, window_length=window_size, polyorder=1)
        else:
            cog_x_smooth = cog_x
            cog_y_smooth = cog_y
        
        # 3. 计算X方向的变化率和趋势
        print("分析X方向变化特征...")
        
        # X方向的一阶和二阶差分
        x_diff1 = np.gradient(cog_x_smooth)  # 速度
        x_diff2 = np.gradient(x_diff1)      # 加速度
        
        # 计算移动窗口内的X方向变化趋势
        trend_window = 10
        x_trends = []
        x_slopes = []
        
        for i in range(len(cog_x_smooth)):
            start_idx = max(0, i - trend_window//2)
            end_idx = min(len(cog_x_smooth), i + trend_window//2 + 1)
            
            if end_idx - start_idx >= 3:
                # 计算线性趋势斜率
                x_vals = cog_x_smooth[start_idx:end_idx]
                frame_vals = np.arange(len(x_vals))
                slope = np.polyfit(frame_vals, x_vals, 1)[0]
                x_slopes.append(slope)
                
                # 判断趋势类型：平缓、上升、下降
                if abs(slope) < 0.5:
                    trend = 0  # 平缓
                elif slope > 0.5:
                    trend = 1  # 上升
                else:
                    trend = -1  # 下降
                x_trends.append(trend)
            else:
                x_slopes.append(0)
                x_trends.append(0)
        
        x_slopes = np.array(x_slopes)
        x_trends = np.array(x_trends)
        
        # 4. 检测X方向的突变点
        print("检测X方向突变点...")
        
        # 动态确定斜率阈值（基于数据特征）
        slope_std = np.std(x_slopes)
        slope_mean = np.mean(x_slopes)
        slope_threshold = max(1.0, slope_mean + 2 * slope_std)  # 自适应阈值
        
        print(f"X方向斜率统计: 均值={slope_mean:.3f}, 标准差={slope_std:.3f}")
        print(f"使用斜率阈值: {slope_threshold:.3f}")
        
        # 找到X方向开始显著上升的点（起跳）
        takeoff_candidates = []
        for i in range(15, len(x_slopes) - 15):
            # 当前斜率显著为正
            current_slope_high = x_slopes[i] > slope_threshold
            
            # 前面一段时间斜率较小（平缓期）
            prev_slopes = x_slopes[max(0, i-15):i]
            prev_slope_low = np.mean(prev_slopes) < slope_threshold * 0.4
            
            # 后面一段时间斜率持续较高（确保是持续上升）
            next_slopes = x_slopes[i:min(len(x_slopes), i+15)]
            next_slope_sustained = np.mean(next_slopes) > slope_threshold * 0.6
            
            # 确保有明显的斜率跳跃
            slope_jump = x_slopes[i] - np.mean(prev_slopes) > slope_threshold * 0.5
            
            if current_slope_high and prev_slope_low and next_slope_sustained and slope_jump:
                takeoff_candidates.append((i, x_slopes[i], slope_jump))
        
        # 找到X方向停止显著上升的点（落地）
        landing_candidates = []
        for i in range(15, len(x_slopes) - 15):
            # 当前斜率较小（不再上升）
            current_slope_low = x_slopes[i] < slope_threshold * 0.4
            
            # 前面一段时间斜率较高（上升期）
            prev_slopes = x_slopes[max(0, i-15):i]
            prev_slope_high = np.mean(prev_slopes) > slope_threshold * 0.6
            
            # 后面一段时间斜率持续较小（确保进入平缓期）
            next_slopes = x_slopes[i:min(len(x_slopes), i+15)]
            next_slope_sustained_low = np.mean(next_slopes) < slope_threshold * 0.5
            
            # 确保有明显的斜率下降
            slope_drop = np.mean(prev_slopes) - x_slopes[i] > slope_threshold * 0.4
            
            if current_slope_low and prev_slope_high and next_slope_sustained_low and slope_drop:
                landing_candidates.append((i, x_slopes[i], slope_drop))
        
        # 5. 选择最佳的起跳和落地时刻
        print(f"起跳候选点: {[c[0] for c in takeoff_candidates]}")
        print(f"落地候选点: {[c[0] for c in landing_candidates]}")
        
        # 选择起跳时刻
        if takeoff_candidates:
            # 选择斜率跳跃最大的点
            takeoff_candidates.sort(key=lambda x: x[2], reverse=True)  # 按斜率跳跃排序
            self.takeoff_frame = takeoff_candidates[0][0]
            print(f"选择起跳帧 {self.takeoff_frame}，斜率跳跃: {takeoff_candidates[0][2]:.3f}")
        else:
            # 备用方案：寻找斜率首次超过阈值的点
            high_slope_indices = np.where(x_slopes > slope_threshold)[0]
            if len(high_slope_indices) > 0:
                self.takeoff_frame = high_slope_indices[0]
            else:
                # 进一步备用：寻找斜率最大的点
                self.takeoff_frame = np.argmax(x_slopes)
            print(f"备用方案：选择起跳帧 {self.takeoff_frame}")
        
        # 选择落地时刻
        if landing_candidates:
            # 选择在起跳之后的第一个明显下降点
            valid_landing = [c for c in landing_candidates if c[0] > self.takeoff_frame + 10]
            if valid_landing:
                valid_landing.sort(key=lambda x: x[2], reverse=True)  # 按斜率下降排序
                self.landing_frame = valid_landing[0][0]
                print(f"选择落地帧 {self.landing_frame}，斜率下降: {valid_landing[0][2]:.3f}")
            else:
                self.landing_frame = landing_candidates[0][0]
        else:
            # 备用方案：在起跳后寻找斜率显著减小的点
            post_takeoff_slopes = x_slopes[self.takeoff_frame + 10:]
            if len(post_takeoff_slopes) > 0:
                # 寻找斜率首次显著下降的点
                low_slope_threshold = slope_threshold * 0.3
                low_slope_indices = np.where(post_takeoff_slopes < low_slope_threshold)[0]
                if len(low_slope_indices) > 0:
                    self.landing_frame = self.takeoff_frame + 10 + low_slope_indices[0]
                else:
                    self.landing_frame = self.takeoff_frame + len(post_takeoff_slopes) // 2
            else:
                self.landing_frame = min(self.takeoff_frame + 30, analysis_frames - 1)
            print(f"备用方案：选择落地帧 {self.landing_frame}")
        
        # 确保落地帧在合理范围内
        self.landing_frame = min(self.landing_frame, analysis_frames - 1)
        self.landing_frame = max(self.landing_frame, self.takeoff_frame + 5)
        
        # 6. 基于X变化重新定义助跑阶段
        approach_end = self.takeoff_frame
        
        # 助跑开始：寻找X方向开始有规律运动的点
        approach_start = 0
        for i in range(0, min(50, approach_end)):
            if x_slopes[i] > 0.1:  # 开始有向前运动
                approach_start = i
                break
        
        # 7. 计算运动学参数
        velocity_x = np.gradient(cog_x_smooth)
        velocity_y = np.gradient(cog_y_smooth)
        acceleration_x = np.gradient(velocity_x)
        acceleration_y = np.gradient(velocity_y)
        
        # 计算X方向运动一致性
        x_direction_consistency = []
        window_size = 8
        for i in range(len(velocity_x)):
            start_idx = max(0, i - window_size//2)
            end_idx = min(len(velocity_x), i + window_size//2 + 1)
            window_velocities = velocity_x[start_idx:end_idx]
            consistency = np.sum(window_velocities > 0) / len(window_velocities)
            x_direction_consistency.append(consistency)
        
        x_direction_consistency = np.array(x_direction_consistency)
        
        # 计算累积X方向距离
        cumulative_x_distance = np.cumsum(np.abs(np.diff(np.concatenate([[cog_x_smooth[0]], cog_x_smooth]))))
        
        # 8. 构建特征用于聚类分析
        features = np.column_stack([
            frames / analysis_frames,  # 时间进度
            (cog_x_smooth - np.min(cog_x_smooth)) / (np.max(cog_x_smooth) - np.min(cog_x_smooth)),  # X位置标准化
            (cog_y_smooth - np.min(cog_y_smooth)) / (np.max(cog_y_smooth) - np.min(cog_y_smooth)),  # Y位置标准化
            x_slopes,  # X方向斜率（关键特征）
            x_trends,  # X方向趋势
            velocity_x,  # X速度
            velocity_y   # Y速度
        ])
        
        # 9. 标准化特征并进行聚类
        scaler = StandardScaler()
        features_scaled = scaler.fit_transform(features)
        
        n_clusters = 3  # 3个阶段：助跑、滞空、落地
        kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        clusters = kmeans.fit_predict(features_scaled)
        
        # 10. 分析各阶段的特征
        print("\n=== 基于X突变的阶段识别结果 ===")
        print(f"助跑阶段: 帧 {approach_start} - {approach_end-1}")
        print(f"滞空阶段: 帧 {self.takeoff_frame} - {self.landing_frame}")
        print(f"落地阶段: 帧 {self.landing_frame+1} - {analysis_frames-1}")
        
        # 各阶段X方向特征分析
        if approach_end > approach_start:
            approach_x_distance = cog_x_smooth[approach_end-1] - cog_x_smooth[approach_start]
            approach_avg_slope = np.mean(x_slopes[approach_start:approach_end])
            print(f"\n助跑阶段特征:")
            print(f"  X方向位移: {approach_x_distance:.2f} 像素")
            print(f"  平均斜率: {approach_avg_slope:.3f}")
        
        if self.landing_frame > self.takeoff_frame:
            flight_x_distance = cog_x_smooth[self.landing_frame] - cog_x_smooth[self.takeoff_frame]
            flight_avg_slope = np.mean(x_slopes[self.takeoff_frame:self.landing_frame])
            print(f"\n滞空阶段特征:")
            print(f"  X方向位移: {flight_x_distance:.2f} 像素")
            print(f"  平均斜率: {flight_avg_slope:.3f}")
            print(f"  滞空时长: {self.landing_frame - self.takeoff_frame} 帧")
        
        # 11. 保存分析结果
        self.motion_analysis = {
            'analysis_frames': analysis_frames,
            'frames': frames,
            'cog_x': cog_x_smooth,
            'cog_y': cog_y_smooth,
            'velocity_x': velocity_x,
            'velocity_y': velocity_y,
            'acceleration_x': acceleration_x,
            'acceleration_y': acceleration_y,
            'x_slopes': x_slopes,
            'x_trends': x_trends,
            'x_direction_consistency': x_direction_consistency,
            'cumulative_x_distance': cumulative_x_distance,
            'clusters': clusters,
            'approach_start': approach_start,
            'approach_end': approach_end,
            'takeoff_frame': self.takeoff_frame,
            'landing_frame': self.landing_frame,
            'features': features,
            'features_scaled': features_scaled,
            'slope_threshold': slope_threshold,
            'takeoff_candidates': takeoff_candidates,
            'landing_candidates': landing_candidates
        }
        
        return self.motion_analysis
    
    def analyze_motion_phases(self, max_frames=200):
        """调用基于X突变的运动阶段分析方法"""
        return self.analyze_motion_phases_x_based(max_frames)
    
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
        
        # 多项式拟合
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
        try:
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
        
        # 获取脚尖起跳前的位置和脚跟落地位置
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
    
    def visualize_x_based_analysis(self, save_plots=True):
        """可视化基于X突变的分析结果"""
        if not hasattr(self, 'motion_analysis'):
            print("请先进行运动阶段分析")
            return
        
        fig, axes = plt.subplots(3, 2, figsize=(15, 12))
        fig.suptitle('基于X方向突变的运动阶段分析', fontsize=16, fontweight='bold')
        
        analysis = self.motion_analysis
        frames = analysis['frames']
        
        # 1. 重心X位置变化和阶段划分
        ax1 = axes[0, 0]
        ax1.plot(frames, analysis['cog_x'], 'b-', linewidth=2, label='重心X位置')
        
        # 标记三个阶段
        ax1.axvspan(analysis['approach_start'], analysis['approach_end']-1, 
                   alpha=0.2, color='green', label='助跑阶段')
        ax1.axvspan(self.takeoff_frame, self.landing_frame, 
                   alpha=0.2, color='red', label='滞空阶段')
        ax1.axvspan(self.landing_frame+1, len(frames)-1, 
                   alpha=0.2, color='orange', label='落地阶段')
        
        ax1.axvline(x=self.takeoff_frame, color='red', linestyle='--', linewidth=2, label='起跳')
        ax1.axvline(x=self.landing_frame, color='purple', linestyle='--', linewidth=2, label='落地')
        
        ax1.set_xlabel('帧数')
        ax1.set_ylabel('X位置 (像素)')
        ax1.set_title('重心X位置变化与阶段划分')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # 2. X方向斜率变化
        ax2 = axes[0, 1]
        ax2.plot(frames, analysis['x_slopes'], 'r-', linewidth=2, label='X方向斜率')
        ax2.axhline(y=analysis['slope_threshold'], color='gray', linestyle='--', 
                   alpha=0.7, label=f'阈值({analysis["slope_threshold"]:.2f})')
        ax2.axvline(x=self.takeoff_frame, color='red', linestyle='--', alpha=0.7, label='起跳')
        ax2.axvline(x=self.landing_frame, color='purple', linestyle='--', alpha=0.7, label='落地')
        
        # 标记候选点
        if 'takeoff_candidates' in analysis:
            takeoff_points = [c[0] for c in analysis['takeoff_candidates']]
            if takeoff_points:
                ax2.scatter(takeoff_points, [analysis['x_slopes'][i] for i in takeoff_points], 
                           color='red', s=50, marker='^', label='起跳候选', zorder=5)
        
        if 'landing_candidates' in analysis:
            landing_points = [c[0] for c in analysis['landing_candidates']]
            if landing_points:
                ax2.scatter(landing_points, [analysis['x_slopes'][i] for i in landing_points], 
                           color='purple', s=50, marker='v', label='落地候选', zorder=5)
        
        ax2.set_xlabel('帧数')
        ax2.set_ylabel('斜率')
        ax2.set_title('X方向斜率变化（突变检测）')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # 3. X方向趋势
        ax3 = axes[1, 0]
        trend_colors = ['blue', 'gray', 'red']
        trend_labels = ['下降', '平缓', '上升']
        for i, (color, label) in enumerate(zip(trend_colors, trend_labels)):
            mask = analysis['x_trends'] == (i-1)
            if np.any(mask):
                ax3.scatter(frames[mask], analysis['cog_x'][mask], 
                           c=color, alpha=0.6, label=label, s=15)
        
        ax3.axvline(x=self.takeoff_frame, color='red', linestyle='--', alpha=0.7, label='起跳')
        ax3.axvline(x=self.landing_frame, color='purple', linestyle='--', alpha=0.7, label='落地')
        ax3.set_xlabel('帧数')
        ax3.set_ylabel('X位置 (像素)')
        ax3.set_title('X方向运动趋势分析')
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        
        # 4. 速度对比
        ax4 = axes[1, 1]
        ax4.plot(frames, analysis['velocity_x'], 'r-', alpha=0.7, label='X速度')
        ax4.plot(frames, analysis['velocity_y'], 'b-', alpha=0.7, label='Y速度')
        ax4.axhline(y=0, color='black', linestyle='-', alpha=0.3)
        ax4.axvline(x=self.takeoff_frame, color='red', linestyle='--', alpha=0.7, label='起跳')
        ax4.axvline(x=self.landing_frame, color='purple', linestyle='--', alpha=0.7, label='落地')
        ax4.set_xlabel('帧数')
        ax4.set_ylabel('速度 (像素/帧)')
        ax4.set_title('X/Y方向速度对比')
        ax4.legend()
        ax4.grid(True, alpha=0.3)
        
        # 5. 阶段聚类结果
        ax5 = axes[2, 0]
        scatter = ax5.scatter(frames, analysis['cog_x'], c=analysis['clusters'], 
                             cmap='viridis', alpha=0.7, s=20)
        ax5.axvline(x=self.takeoff_frame, color='red', linestyle='--', alpha=0.7, label='起跳')
        ax5.axvline(x=self.landing_frame, color='purple', linestyle='--', alpha=0.7, label='落地')
        ax5.set_xlabel('帧数')
        ax5.set_ylabel('X位置 (像素)')
        ax5.set_title('运动阶段聚类结果')
        ax5.legend()
        plt.colorbar(scatter, ax=ax5, label='聚类阶段')
        ax5.grid(True, alpha=0.3)
        
        # 6. 重心轨迹
        ax6 = axes[2, 1]
        # 用不同颜色显示不同阶段
        approach_mask = frames < self.takeoff_frame
        flight_mask = (frames >= self.takeoff_frame) & (frames <= self.landing_frame)
        landing_mask = frames > self.landing_frame
        
        if np.any(approach_mask):
            ax6.plot(analysis['cog_x'][approach_mask], analysis['cog_y'][approach_mask], 
                    'g-', alpha=0.8, linewidth=2, label='助跑阶段')
        
        if np.any(flight_mask):
            ax6.plot(analysis['cog_x'][flight_mask], analysis['cog_y'][flight_mask], 
                    'r-', alpha=0.8, linewidth=3, label='滞空阶段')
        
        if np.any(landing_mask):
            ax6.plot(analysis['cog_x'][landing_mask], analysis['cog_y'][landing_mask], 
                    'orange', alpha=0.8, linewidth=2, label='落地阶段')
        
        ax6.scatter(analysis['cog_x'][self.takeoff_frame], analysis['cog_y'][self.takeoff_frame], 
                   color='red', s=100, marker='o', label='起跳点', zorder=5)
        ax6.scatter(analysis['cog_x'][self.landing_frame], analysis['cog_y'][self.landing_frame], 
                   color='purple', s=100, marker='s', label='落地点', zorder=5)
        
        ax6.invert_yaxis()  # 图像坐标系Y轴向下
        ax6.set_xlabel('X位置 (像素)')
        ax6.set_ylabel('Y位置 (像素)')
        ax6.set_title('重心轨迹（按阶段着色）')
        ax6.legend()
        ax6.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_plots:
            plt.savefig('基于X突变的运动分析.png', dpi=300, bbox_inches='tight')
            print("基于X突变的分析图表已保存")
        
        plt.show()
    
    def visualize_analysis(self, save_plots=True):
        """生成所有可视化结果"""
        # 首先显示基于X突变的分析
        self.visualize_x_based_analysis(save_plots)
        
        # 然后显示综合分析图
        print("\n=== 生成综合分析图表 ===")
        
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        fig.suptitle('跳远动作综合分析结果', fontsize=16, fontweight='bold')
        
        # 1. 重心轨迹图
        ax1 = axes[0, 0]
        if self.center_of_gravity is not None:
            ax1.plot(self.center_of_gravity[:, 0], self.center_of_gravity[:, 1], 'b-', alpha=0.7)
            ax1.invert_yaxis()  # 图像坐标系Y轴向下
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
            ax2.invert_yaxis()  # 图像坐标系Y轴向下
            ax2.set_xlabel('水平位置 (像素)')
            ax2.set_ylabel('垂直位置 (像素)')
            ax2.set_title('滞空轨迹拟合')
            ax2.legend()
            ax2.grid(True, alpha=0.3)
        
        # 3. 垂直速度变化
        ax3 = axes[0, 2]
        if hasattr(self, 'motion_analysis'):
            frames = self.motion_analysis['frames']
            ax3.plot(frames, self.motion_analysis['velocity_y'], 'b-', alpha=0.7)
            ax3.axvline(x=self.takeoff_frame, color='green', linestyle='--', label='起跳')
            ax3.axvline(x=self.landing_frame, color='red', linestyle='--', label='落地')
            ax3.invert_yaxis()  # 图像坐标系Y轴向下
            ax3.set_xlabel('帧数')
            ax3.set_ylabel('垂直速度 (像素/帧)')
            ax3.set_title('垂直速度变化')
            ax3.legend()
            ax3.grid(True, alpha=0.3)
        
        # 4. 运动阶段聚类
        ax4 = axes[1, 0]
        if hasattr(self, 'motion_analysis'):
            analysis = self.motion_analysis
            scatter = ax4.scatter(analysis['frames'], analysis['cog_y'], 
                                c=analysis['clusters'], cmap='viridis', alpha=0.7)
            ax4.invert_yaxis()  # 图像坐标系Y轴向下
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
            plt.savefig('跳远综合分析结果.png', dpi=300, bbox_inches='tight')
            print("综合分析图表已保存")
        
        plt.show()
    
    def analyze_x_motion_phases_summary(self):
        """生成X方向运动分析摘要"""
        if not hasattr(self, 'motion_analysis'):
            print("请先进行运动阶段分析")
            return
        
        analysis = self.motion_analysis
        
        print("\n" + "="*60)
        print("     基于X方向突变的运动分析摘要")
        print("="*60)
        
        print(f"分析帧数范围: 0 - {analysis['analysis_frames']-1}")
        print(f"总X方向位移: {analysis['cog_x'][-1] - analysis['cog_x'][0]:.2f} 像素")
        print(f"使用的斜率阈值: {analysis['slope_threshold']:.3f}")
        
        print(f"\n阶段划分结果:")
        print(f"助跑阶段: 帧 {analysis['approach_start']} - {analysis['approach_end']-1} ({analysis['approach_end'] - analysis['approach_start']} 帧)")
        print(f"滞空阶段: 帧 {self.takeoff_frame} - {self.landing_frame} ({self.landing_frame - self.takeoff_frame} 帧)")
        print(f"落地阶段: 帧 {self.landing_frame+1} - {analysis['analysis_frames']-1} ({analysis['analysis_frames'] - self.landing_frame - 1} 帧)")
        
        print(f"\n各阶段特征:")
        
        # 助跑阶段
        approach_frames = range(analysis['approach_start'], analysis['approach_end'])
        if len(approach_frames) > 0:
            approach_x_vel = np.mean(analysis['velocity_x'][approach_frames])
            approach_x_slope = np.mean(analysis['x_slopes'][approach_frames])
            print(f"助跑阶段:")
            print(f"  平均X速度: {approach_x_vel:.2f} 像素/帧")
            print(f"  平均X斜率: {approach_x_slope:.3f}")
        
        # 滞空阶段
        if self.landing_frame > self.takeoff_frame:
            flight_frames = range(self.takeoff_frame, self.landing_frame)
            flight_x_vel = np.mean(analysis['velocity_x'][flight_frames])
            flight_x_slope = np.mean(analysis['x_slopes'][flight_frames])
            flight_x_distance = analysis['cog_x'][self.landing_frame] - analysis['cog_x'][self.takeoff_frame]
            print(f"滞空阶段:")
            print(f"  平均X速度: {flight_x_vel:.2f} 像素/帧")
            print(f"  平均X斜率: {flight_x_slope:.3f}")
            print(f"  X方向位移: {flight_x_distance:.2f} 像素")
        
        print("="*60)
    
    def generate_report(self):
        """生成分析报告"""
        print("\n" + "="*70)
        print("           跳远动作分析报告（基于X方向突变检测）")
        print("="*70)
        
        if self.df_cleaned is not None:
            print(f"数据概况:")
            print(f"  - 总帧数: {len(self.df_cleaned)}")
            print(f"  - 数据点数: {len(self.data_columns)}")
            print(f"  - 数据处理: 保留完整数据，仅填补缺失值")
        
        if hasattr(self, 'motion_analysis'):
            analysis = self.motion_analysis
            print(f"\n运动阶段分析:")
            print(f"  - 检测方法: 基于重心X方向斜率突变")
            print(f"  - 斜率阈值: {analysis['slope_threshold']:.3f}")
            print(f"  - 起跳帧: {self.takeoff_frame}")
            print(f"  - 落地帧: {self.landing_frame}")
            print(f"  - 滞空时长: {self.landing_frame - self.takeoff_frame} 帧")
            
            if 'takeoff_candidates' in analysis and analysis['takeoff_candidates']:
                print(f"  - 起跳候选点数: {len(analysis['takeoff_candidates'])}")
            if 'landing_candidates' in analysis and analysis['landing_candidates']:
                print(f"  - 落地候选点数: {len(analysis['landing_candidates'])}")
        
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
        
        print("="*70)
        
        # 调用X方向运动分析摘要
        self.analyze_x_motion_phases_summary()

# 主程序
def quick_analysis(file_path, actual_distance_m=None, max_frames=200):
    """快速跳远分析函数（基于X突变检测）"""
    print("开始快速跳远分析（X突变检测版）...")
    
    analyzer = LongJumpAnalyzer()
    
    try:
        print("1/5 简化数据预处理...")
        analyzer.preprocess_data(file_path)
        
        print("2/5 计算重心...")
        analyzer.calculate_center_of_gravity()
        
        print("3/5 X突变检测分析...")
        analyzer.analyze_motion_phases(max_frames=max_frames)
        
        print("4/5 拟合轨迹...")
        analyzer.fit_flight_trajectory()
        
        print("5/5 计算成绩...")
        analyzer.calculate_jump_distance(actual_distance_m=actual_distance_m)
        
        analyzer.visualize_analysis()
        analyzer.generate_report()
        
        return analyzer
        
    except Exception as e:
        print(f"分析过程中出现错误: {e}")
        return None

# 使用示例
if __name__ == "__main__":
    # 运行主程序，计算问题一
    result = quick_analysis(
        file_path="excel_data\附件5\运动者11的跳远位置信息.xlsx",
        actual_distance_m=1.58,
        max_frames=200
    )

    # 运行主程序，计算
    # result = quick_analysis(
    #     file_path="excel_data\附件5\运动者11的跳远位置信息.xlsx",
    #     actual_distance_m=0.003515,     # 传入比例尺，从而计算成绩，1像素 = 0.003515米
    #     max_frames=200
    # )
