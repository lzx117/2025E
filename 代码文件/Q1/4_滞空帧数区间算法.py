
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
        
        # analyzer.visualize_analysis()
        # analyzer.generate_report()
        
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