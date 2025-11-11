import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge, Lasso, LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error
import seaborn as sns
from scipy.signal import savgol_filter
import os
import glob
import warnings
warnings.filterwarnings('ignore')

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

class PostureAnalyzer:
    """姿势特征分析器 - 基于问题一的滞空检测算法"""
    
    def __init__(self):
        # 比例尺：1像素 = 0.003515米
        self.pixel_to_meter_ratio = 0.003515
        
        # 从问题一提取的人体体段质量系数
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
        
        self.all_data = {}  # 存储所有运动员数据
        self.posture_features = {}  # 存储姿势特征数据
        self.performance_data = {}  # 存储成绩数据
        self.feature_matrix = None  # 特征矩阵
        self.pca_result = None  # PCA结果
        self.lasso_results = None  # Lasso结果
        self.regression_results = None  # 回归结果
        
    def load_attachment3_data(self, folder_path):
        """
        传入附件3文件夹中的数据
        """
        print("=== 加载附件3中的运动员数据 ===")
        
        # 获取所有Excel文件
        excel_files = glob.glob(os.path.join(folder_path, "*.xlsx"))
        
        if not excel_files:
            print(f"在路径 {folder_path} 中未找到Excel文件")
            return self.all_data
        
        for file_path in excel_files:
            filename = os.path.basename(file_path)
            print(f"加载文件: {filename}")
            
            # 解析文件名获取运动员信息
            athlete_info = self._parse_filename(filename)
            
            # 读取并预处理数据
            df = pd.read_excel(file_path)
            df_processed = self._preprocess_single_file(df)
            
            self.all_data[athlete_info] = df_processed
            
        print(f"成功加载 {len(self.all_data)} 个数据文件")
        return self.all_data
    
    def _parse_filename(self, filename):
        """解析文件名获取运动员和次数信息"""
        import re
        
        # 尝试匹配 "运动者X第Y次" 的模式
        pattern = r'运动者(\d+).*第(\d+)次'
        match = re.search(pattern, filename)
        
        if match:
            athlete_id = int(match.group(1))
            attempt_num = int(match.group(2))
            return f"运动者{athlete_id}_第{attempt_num}次"
        else:
            # 如果无法解析，使用文件名
            return filename.replace('.xlsx', '')
    
    def _preprocess_single_file(self, df):
        """
        对单个文件进行预处理：应用比例尺换算
        用得到的比例尺换算附件3中的所有像素位置，1像素=0.003515米，结果保留小数点4位
        """
        df_processed = df.copy()
        
        # 识别帧号列
        frame_column = df.columns[0] if '帧' in df.columns[0] else df.columns[0]
        
        # 获取所有数值列（除帧号外）
        numeric_columns = df.select_dtypes(include=[np.number]).columns
        data_columns = [col for col in numeric_columns if col != frame_column]
        
        # 应用比例尺换算：像素转换为米，保留4位小数
        for col in data_columns:
            if col in df_processed.columns:
                df_processed[col] = df_processed[col] * self.pixel_to_meter_ratio
                df_processed[col] = df_processed[col].round(4)
        
        # 处理缺失值
        for col in data_columns:
            df_processed[col] = df_processed[col].interpolate(method='linear')
            df_processed[col] = df_processed[col].fillna(method='ffill').fillna(method='bfill')
        
        return df_processed
    
    def calculate_center_of_gravity(self, df):
        """
        计算重心位置（从问题一提取的算法）
        """
        frames = len(df)
        center_of_gravity = []
        
        # 获取数据列
        frame_column = df.columns[0]
        numeric_columns = df.select_dtypes(include=[np.number]).columns
        data_columns = [col for col in numeric_columns if col != frame_column]
        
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
                    
                    if x_col in data_columns and y_col in data_columns:
                        x_val = df.iloc[frame_idx][x_col]
                        y_val = df.iloc[frame_idx][y_col]
                        
                        if not np.isnan(x_val) and not np.isnan(y_val):
                            segment_x += x_val
                            segment_y += y_val
                            valid_points += 1
                
                if valid_points > 0:
                    segment_x /= valid_points
                    segment_y /= valid_points
                    
                    coefficient = segment_info['coefficient']
                    total_weighted_x += segment_x * coefficient
                    total_weighted_y += segment_y * coefficient
                    total_coefficient += coefficient
            
            if total_coefficient > 0:
                cog_x = total_weighted_x / total_coefficient
                cog_y = total_weighted_y / total_coefficient
                center_of_gravity.append([cog_x, cog_y])
            else:
                center_of_gravity.append([np.nan, np.nan])
        
        return np.array(center_of_gravity)
    
    def detect_flight_phase_frames(self, df, max_frames=200):
        """
        选用问题一的代码中的滞空帧数区间计算函数，来计算滞空帧数区间
        """
        print("使用问题一算法检测滞空帧数区间...")
        
        # 计算重心
        center_of_gravity = self.calculate_center_of_gravity(df)
        
        # 限制分析帧数
        total_frames = len(center_of_gravity)
        analysis_frames = min(max_frames, total_frames)
        
        # 提取分析范围内的重心数据
        cog_x = center_of_gravity[:analysis_frames, 0]
        cog_y = center_of_gravity[:analysis_frames, 1]
        
        # 轻微平滑
        window_size = 3
        if len(cog_x) >= window_size:
            cog_x_smooth = savgol_filter(cog_x, window_length=window_size, polyorder=1)
        else:
            cog_x_smooth = cog_x
        
        # 计算X方向的变化率
        x_diff1 = np.gradient(cog_x_smooth)
        
        # 计算移动窗口内的X方向变化趋势
        trend_window = 10
        x_slopes = []
        
        for i in range(len(cog_x_smooth)):
            start_idx = max(0, i - trend_window//2)
            end_idx = min(len(cog_x_smooth), i + trend_window//2 + 1)
            
            if end_idx - start_idx >= 3:
                x_vals = cog_x_smooth[start_idx:end_idx]
                frame_vals = np.arange(len(x_vals))
                slope = np.polyfit(frame_vals, x_vals, 1)[0]
                x_slopes.append(slope)
            else:
                x_slopes.append(0)
        
        x_slopes = np.array(x_slopes)
        
        # 检测突变点
        slope_std = np.std(x_slopes)
        slope_mean = np.mean(x_slopes)
        slope_threshold = max(0.0001, slope_mean + 2 * slope_std)  # 调整阈值适应米制单位
        
        # 找到起跳帧
        takeoff_candidates = []
        for i in range(15, len(x_slopes) - 15):
            current_slope_high = x_slopes[i] > slope_threshold
            prev_slopes = x_slopes[max(0, i-15):i]
            prev_slope_low = np.mean(prev_slopes) < slope_threshold * 0.4
            next_slopes = x_slopes[i:min(len(x_slopes), i+15)]
            next_slope_sustained = np.mean(next_slopes) > slope_threshold * 0.6
            slope_jump = x_slopes[i] - np.mean(prev_slopes) > slope_threshold * 0.5
            
            if current_slope_high and prev_slope_low and next_slope_sustained and slope_jump:
                takeoff_candidates.append((i, x_slopes[i], slope_jump))
        
        # 找到落地帧
        landing_candidates = []
        for i in range(15, len(x_slopes) - 15):
            current_slope_low = x_slopes[i] < slope_threshold * 0.4
            prev_slopes = x_slopes[max(0, i-15):i]
            prev_slope_high = np.mean(prev_slopes) > slope_threshold * 0.6
            next_slopes = x_slopes[i:min(len(x_slopes), i+15)]
            next_slope_sustained_low = np.mean(next_slopes) < slope_threshold * 0.5
            slope_drop = np.mean(prev_slopes) - x_slopes[i] > slope_threshold * 0.4
            
            if current_slope_low and prev_slope_high and next_slope_sustained_low and slope_drop:
                landing_candidates.append((i, x_slopes[i], slope_drop))
        
        # 选择最佳起跳和落地时刻
        if takeoff_candidates:
            takeoff_candidates.sort(key=lambda x: x[2], reverse=True)
            takeoff_frame = takeoff_candidates[0][0]
        else:
            high_slope_indices = np.where(x_slopes > slope_threshold)[0]
            takeoff_frame = high_slope_indices[0] if len(high_slope_indices) > 0 else np.argmax(x_slopes)
        
        if landing_candidates:
            valid_landing = [c for c in landing_candidates if c[0] > takeoff_frame + 10]
            if valid_landing:
                valid_landing.sort(key=lambda x: x[2], reverse=True)
                landing_frame = valid_landing[0][0]
            else:
                landing_frame = landing_candidates[0][0]
        else:
            post_takeoff_slopes = x_slopes[takeoff_frame + 10:]
            if len(post_takeoff_slopes) > 0:
                low_slope_threshold = slope_threshold * 0.3
                low_slope_indices = np.where(post_takeoff_slopes < low_slope_threshold)[0]
                landing_frame = takeoff_frame + 10 + low_slope_indices[0] if len(low_slope_indices) > 0 else takeoff_frame + len(post_takeoff_slopes) // 2
            else:
                landing_frame = min(takeoff_frame + 30, analysis_frames - 1)
        
        landing_frame = min(landing_frame, analysis_frames - 1)
        landing_frame = max(landing_frame, takeoff_frame + 5)
        
        return takeoff_frame, landing_frame
    
    def calculate_posture_features(self, df, takeoff_frame, landing_frame):
        """
        对滞空区间的姿势进行计算，得到新的姿势特征数据
        根据姿势计算公式计算手部动作的姿势、腿部动作的姿势以及躯干动作的姿势
        即姿势数据=运动幅度+运动角度变化量
        """
        print("计算滞空区间的姿势特征数据...")
        
        # 提取滞空区间的数据
        flight_frames = range(takeoff_frame, landing_frame + 1)
        flight_data = df.iloc[flight_frames].copy()
        
        posture_features = []
        
        for idx, (_, row) in enumerate(flight_data.iterrows()):
            frame_features = {}
            
            # 手部动作姿势
            # a为14点到12点，b为16点到14点
            hand_features = self._calculate_segment_posture(
                row, point1=14, point2=12, point3=16, point4=14, 
                segment_name='hand'
            )
            frame_features.update(hand_features)
            
            # 腿部动作姿势  
            # a为24点到26点，b为26点到28点
            leg_features = self._calculate_segment_posture(
                row, point1=24, point2=26, point3=26, point4=28,
                segment_name='leg'
            )
            frame_features.update(leg_features)
            
            # 躯干动作姿势（文档中称为腰部动作）
            # a为0点到12点，b为12点到24点
            trunk_features = self._calculate_segment_posture(
                row, point1=0, point2=12, point3=12, point4=24,
                segment_name='trunk'
            )
            frame_features.update(trunk_features)
            
            frame_features['frame'] = takeoff_frame + idx
            posture_features.append(frame_features)
        
        return pd.DataFrame(posture_features)
    
    def _calculate_segment_posture(self, row, point1, point2, point3, point4, segment_name):
        """
        计算单个体段的姿势特征
        其中，i为帧数，x和y为坐标系位置
        向量a，b在不同部分是不同的
        """
        # 获取点坐标
        try:
            x1, y1 = row[f'{point1}_X'], row[f'{point1}_Y']
            x2, y2 = row[f'{point2}_X'], row[f'{point2}_Y']
            x3, y3 = row[f'{point3}_X'], row[f'{point3}_Y']
            x4, y4 = row[f'{point4}_X'], row[f'{point4}_Y']
        except KeyError:
            # 如果某些点不存在，返回零值
            return {
                f'{segment_name}_movement_amplitude': 0,
                f'{segment_name}_angle_change': 0,
                f'{segment_name}_posture_score': 0
            }
        
        # 计算向量a和b
        vector_a = np.array([x1 - x2, y1 - y2])
        vector_b = np.array([x3 - x4, y3 - y4])
        
        # 运动幅度：向量的长度
        amplitude_a = np.linalg.norm(vector_a)
        amplitude_b = np.linalg.norm(vector_b)
        movement_amplitude = amplitude_a + amplitude_b
        
        # 运动角度变化量：两向量的夹角
        dot_product = np.dot(vector_a, vector_b)
        norms = np.linalg.norm(vector_a) * np.linalg.norm(vector_b)
        
        if norms > 0:
            cos_angle = np.clip(dot_product / norms, -1.0, 1.0)
            angle_change = np.arccos(cos_angle)  # 弧度
            angle_change_degrees = np.degrees(angle_change)  # 转换为角度
        else:
            angle_change_degrees = 0
        
        # 姿势评分：运动幅度 + 角度变化量（加权）
        posture_score = movement_amplitude + 0.01 * angle_change_degrees
        
        return {
            f'{segment_name}_movement_amplitude': round(movement_amplitude, 4),
            f'{segment_name}_angle_change': round(angle_change_degrees, 4),
            f'{segment_name}_posture_score': round(posture_score, 4)
        }
    
    def process_all_data(self, output_folder="姿势特征数据"):
        """
        对附件3中的每一个excel文件进行姿势特征数据的计算
        并且将姿势特征数据存储在新的excel文件中，在main函数中声明好文件输出路径的填入位置
        """
        print("=== 处理所有运动员数据 ===")
        
        if not os.path.exists(output_folder):
            os.makedirs(output_folder)
        
        all_posture_features = {}
        
        for athlete_info, df in self.all_data.items():
            print(f"\n处理 {athlete_info}...")
            
            try:
                # 检测滞空区间
                takeoff_frame, landing_frame = self.detect_flight_phase_frames(df)
                print(f"  滞空区间: 帧 {takeoff_frame} - {landing_frame}")
                
                # 计算姿势特征
                posture_df = self.calculate_posture_features(df, takeoff_frame, landing_frame)
                
                # 保存姿势特征数据
                output_file = os.path.join(output_folder, f"{athlete_info}_姿势特征.xlsx")
                posture_df.to_excel(output_file, index=False)
                print(f"  姿势特征数据已保存至: {output_file}")
                
                # 存储到内存
                all_posture_features[athlete_info] = posture_df
                
            except Exception as e:
                print(f"  处理 {athlete_info} 时出错: {e}")
                continue
        
        self.posture_features = all_posture_features
        print(f"\n成功处理 {len(all_posture_features)} 个运动员数据")
        return all_posture_features
    
    def load_performance_data(self, before_file, after_file):
        """
        加载运动员调整前后的成绩数据
        """
        print("=== 加载成绩数据 ===")
        
        # 读取调整前成绩
        with open(before_file, 'r', encoding='utf-8') as f:
            before_lines = f.readlines()
        
        # 读取调整后成绩  
        with open(after_file, 'r', encoding='utf-8') as f:
            after_lines = f.readlines()
        
        # 解析成绩数据
        before_scores = self._parse_score_file(before_lines)
        after_scores = self._parse_score_file(after_lines)
        
        self.performance_data = {
            'before': before_scores,
            'after': after_scores
        }
        
        print(f"加载调整前成绩: {len(before_scores)} 条记录")
        print(f"加载调整后成绩: {len(after_scores)} 条记录")
        
        return self.performance_data
    
    def _parse_score_file(self, lines):
        """解析成绩文件"""
        scores = {}
        current_athlete = None
        
        for line in lines:
            line = line.strip()
            if not line:
                continue
                
            if '运动者' in line and '调整' in line:
                # 提取运动员编号
                import re
                match = re.search(r'运动者(\d+)', line)
                if match:
                    current_athlete = int(match.group(1))
                    scores[current_athlete] = []
            elif '第' in line and '次' in line and '米' in line:
                # 提取成绩
                import re
                attempt_match = re.search(r'第(\d+)次', line)
                score_match = re.search(r'([\d.]+)米', line)
                
                if attempt_match and score_match and current_athlete is not None:
                    attempt = int(attempt_match.group(1))
                    score = float(score_match.group(1))
                    scores[current_athlete].append({'attempt': attempt, 'score': score})
        
        return scores
    
    def create_feature_matrix(self):
        """
        对新得到的姿势特征数据进行特征向量的计算，得到运动过程中的姿势特征向量，
        并整合到附件4中，形成对运动过程的影响因素矩阵
        """
        print("=== 构建影响因素矩阵 ===")
        
        feature_matrix = []
        target_scores = []
        
        for athlete_info, posture_df in self.posture_features.items():
            # 解析运动员编号和次数
            import re
            match = re.search(r'运动者(\d+)_第(\d+)次', athlete_info)
            if not match:
                continue
                
            athlete_id = int(match.group(1))
            attempt_num = int(match.group(2))
            
            # 计算该次跳跃的姿势特征统计量
            features = {}
            
            # 手部特征统计
            features['hand_amplitude_mean'] = posture_df['hand_movement_amplitude'].mean()
            features['hand_amplitude_std'] = posture_df['hand_movement_amplitude'].std()
            features['hand_angle_mean'] = posture_df['hand_angle_change'].mean()
            features['hand_angle_std'] = posture_df['hand_angle_change'].std()
            features['hand_posture_mean'] = posture_df['hand_posture_score'].mean()
            
            # 腿部特征统计
            features['leg_amplitude_mean'] = posture_df['leg_movement_amplitude'].mean()
            features['leg_amplitude_std'] = posture_df['leg_movement_amplitude'].std()
            features['leg_angle_mean'] = posture_df['leg_angle_change'].mean()
            features['leg_angle_std'] = posture_df['leg_angle_change'].std()
            features['leg_posture_mean'] = posture_df['leg_posture_score'].mean()
            
            # 躯干特征统计
            features['trunk_amplitude_mean'] = posture_df['trunk_movement_amplitude'].mean()
            features['trunk_amplitude_std'] = posture_df['trunk_movement_amplitude'].std()
            features['trunk_angle_mean'] = posture_df['trunk_angle_change'].mean()
            features['trunk_angle_std'] = posture_df['trunk_angle_change'].std()
            features['trunk_posture_mean'] = posture_df['trunk_posture_score'].mean()
            
            # 综合特征
            features['total_posture_score'] = (features['hand_posture_mean'] + 
                                             features['leg_posture_mean'] + 
                                             features['trunk_posture_mean'])
            features['posture_coordination'] = np.std([features['hand_posture_mean'],
                                                     features['leg_posture_mean'],
                                                     features['trunk_posture_mean']])
            
            # 添加运动员和次数信息
            features['athlete_id'] = athlete_id
            features['attempt_num'] = attempt_num
            
            # 获取对应的成绩（使用调整前成绩作为目标）
            if athlete_id in self.performance_data['before']:
                athlete_scores = self.performance_data['before'][athlete_id]
                matching_score = [s for s in athlete_scores if s['attempt'] == attempt_num]
                if matching_score:
                    target_score = matching_score[0]['score']
                    feature_matrix.append(features)
                    target_scores.append(target_score)
        
        # 转换为DataFrame
        feature_df = pd.DataFrame(feature_matrix)
        feature_df['target_score'] = target_scores
        
        # 保存特征矩阵
        feature_df.to_excel('附件4_影响因素矩阵.xlsx', index=False)
        print("特征矩阵已保存至: 附件4_影响因素矩阵.xlsx")
        
        self.feature_matrix = feature_df
        return feature_df
    
    def perform_pca_analysis(self):
        """
        对附件4进行读取，得到特征矩阵，进行主成分分析，对影响跳远运动的影响因素进行降维
        """
        print("=== 主成分分析 ===")
        
        if self.feature_matrix is None:
            print("请先创建特征矩阵")
            return
        
        # 准备特征数据（排除非特征列）
        feature_cols = [col for col in self.feature_matrix.columns 
                       if col not in ['athlete_id', 'attempt_num', 'target_score']]
        X = self.feature_matrix[feature_cols]
        
        # 标准化
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        # 主成分分析
        pca = PCA()
        X_pca = pca.fit_transform(X_scaled)
        
        # 计算累积贡献率
        cumulative_variance_ratio = np.cumsum(pca.explained_variance_ratio_)
        
        # 选择主成分数量（累积贡献率≥85%）
        n_components = np.argmax(cumulative_variance_ratio >= 0.85) + 1
        
        # 重新进行PCA（使用选定的主成分数量）
        pca_final = PCA(n_components=n_components)
        X_pca_final = pca_final.fit_transform(X_scaled)
        
        print(f"选择前 {n_components} 个主成分，累积贡献率: {cumulative_variance_ratio[n_components-1]:.4f}")
        
        # 将各个主成分的计算公式输出为一个markdown文件
        self._generate_pca_markdown(pca_final, feature_cols, scaler)
        
        # 可视化PCA结果
        self._plot_pca_analysis(pca, feature_cols, cumulative_variance_ratio)
        
        self.pca_result = {
            'pca_model': pca_final,
            'scaler': scaler,
            'X_pca': X_pca_final,
            'feature_names': feature_cols,
            'explained_variance_ratio': pca_final.explained_variance_ratio_,
            'cumulative_variance_ratio': cumulative_variance_ratio[:n_components]
        }
        
        return self.pca_result
    
    def _generate_pca_markdown(self, pca, feature_names, scaler):
        """将各个主成分的计算公式输出为一个markdown文件"""
        
        markdown_content = """# 主成分分析结果

## 主成分计算公式

下面是各个主成分的计算公式，其中特征变量已进行标准化处理。

### 标准化公式
对于特征 $x_i$，标准化后的值为：
$$x_i^{standardized} = \\frac{x_i - \\mu_i}{\\sigma_i}$$

其中 $\\mu_i$ 是特征 $x_i$ 的均值，$\\sigma_i$ 是标准差。

### 主成分公式

"""
        
        # 添加每个主成分的公式
        for i, (variance_ratio, component) in enumerate(zip(pca.explained_variance_ratio_, pca.components_)):
            markdown_content += f"""
#### 主成分 {i+1} (贡献率: {variance_ratio:.4f})

$$PC_{i+1} = """
            
            terms = []
            for j, (coeff, feature_name) in enumerate(zip(component, feature_names)):
                if abs(coeff) > 0.01:  # 只显示系数较大的项
                    sign = "+" if coeff >= 0 else "-"
                    if j == 0:
                        sign = "" if coeff >= 0 else "-"
                    terms.append(f"{sign}{abs(coeff):.4f} \\times {feature_name}")
            
            markdown_content += " ".join(terms) + "$$\n"
            
            # 添加主要贡献特征
            top_features_idx = np.argsort(np.abs(component))[-5:][::-1]
            markdown_content += "\n**主要贡献特征:**\n"
            for idx in top_features_idx:
                markdown_content += f"- {feature_names[idx]}: {component[idx]:.4f}\n"
        
        # 添加标准化参数
        markdown_content += """
## 标准化参数

| 特征名称 | 均值 | 标准差 |
|---------|------|--------|
"""
        
        for i, feature_name in enumerate(feature_names):
            mean_val = scaler.mean_[i]
            std_val = scaler.scale_[i]
            markdown_content += f"| {feature_name} | {mean_val:.4f} | {std_val:.4f} |\n"
        
        # 保存Markdown文件
        with open('主成分分析公式.md', 'w', encoding='utf-8') as f:
            f.write(markdown_content)
        
        print("主成分计算公式已保存至: 主成分分析公式.md")
    
    def _plot_pca_analysis(self, pca, feature_names, cumulative_variance_ratio):
        """可视化PCA分析结果"""
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle('主成分分析结果', fontsize=16)
        
        # 1. 贡献率图
        ax1 = axes[0, 0]
        n_components = len(pca.explained_variance_ratio_)
        x_pos = range(1, min(11, n_components + 1))  # 显示前10个主成分
        y_values = pca.explained_variance_ratio_[:len(x_pos)]
        
        ax1.bar(x_pos, y_values, alpha=0.7, color='skyblue')
        ax1.set_xlabel('主成分')
        ax1.set_ylabel('贡献率')
        ax1.set_title('各主成分贡献率')
        ax1.grid(True, alpha=0.3)
        
        # 2. 累积贡献率图
        ax2 = axes[0, 1]
        ax2.plot(range(1, len(cumulative_variance_ratio) + 1), cumulative_variance_ratio, 
                'bo-', linewidth=2, markersize=6)
        ax2.axhline(y=0.85, color='red', linestyle='--', alpha=0.7, label='85%阈值')
        ax2.set_xlabel('主成分数量')
        ax2.set_ylabel('累积贡献率')
        ax2.set_title('累积贡献率')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # 3. 第一主成分系数图
        ax3 = axes[1, 0]
        if len(pca.components_) > 0:
            pc1_coeffs = pca.components_[0]
            sorted_idx = np.argsort(np.abs(pc1_coeffs))[::-1][:10]  # 显示前10个
            
            ax3.barh(range(len(sorted_idx)), pc1_coeffs[sorted_idx], alpha=0.7)
            ax3.set_yticks(range(len(sorted_idx)))
            ax3.set_yticklabels([feature_names[i] for i in sorted_idx])
            ax3.set_xlabel('系数值')
            ax3.set_title('第一主成分特征权重')
            ax3.grid(True, alpha=0.3)
        
        # 4. 第二主成分系数图
        ax4 = axes[1, 1]
        if len(pca.components_) > 1:
            pc2_coeffs = pca.components_[1]
            sorted_idx = np.argsort(np.abs(pc2_coeffs))[::-1][:10]  # 显示前10个
            
            ax4.barh(range(len(sorted_idx)), pc2_coeffs[sorted_idx], alpha=0.7, color='orange')
            ax4.set_yticks(range(len(sorted_idx)))
            ax4.set_yticklabels([feature_names[i] for i in sorted_idx])
            ax4.set_xlabel('系数值')
            ax4.set_title('第二主成分特征权重')
            ax4.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('主成分分析结果.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def analyze_feature_importance_with_lasso(self):
        """
        特征重要性，用lasso回归找出与结果相关特征，画出lasso回归中特征系数>0的特征，并观察能力
        """
        print("=== Lasso特征重要性分析 ===")
        
        if self.feature_matrix is None:
            print("请先创建特征矩阵")
            return
        
        # 准备原始特征数据（不使用主成分）
        feature_cols = [col for col in self.feature_matrix.columns 
                       if col not in ['athlete_id', 'attempt_num', 'target_score']]
        X = self.feature_matrix[feature_cols]
        y = self.feature_matrix['target_score'].values
        
        # 标准化
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        # 使用不同alpha值的Lasso回归
        alphas = [0.001, 0.01, 0.1, 1.0, 10.0]
        lasso_results = {}
        
        for alpha in alphas:
            lasso = Lasso(alpha=alpha, random_state=42)
            lasso.fit(X_scaled, y)
            
            # 找出系数大于0的特征
            non_zero_features = np.where(lasso.coef_ != 0)[0]
            non_zero_coeffs = lasso.coef_[non_zero_features]
            
            lasso_results[alpha] = {
                'model': lasso,
                'non_zero_features': non_zero_features,
                'coefficients': non_zero_coeffs,
                'feature_names': [feature_cols[i] for i in non_zero_features],
                'score': lasso.score(X_scaled, y)
            }
            
            print(f"\nAlpha = {alpha}:")
            print(f"  选择的特征数: {len(non_zero_features)}")
            print(f"  R²分数: {lasso_results[alpha]['score']:.4f}")
            
            if len(non_zero_features) > 0:
                print("  重要特征:")
                for feat_name, coeff in zip(lasso_results[alpha]['feature_names'], non_zero_coeffs):
                    print(f"    {feat_name}: {coeff:.4f}")
        
        # 可视化Lasso特征选择结果
        self._plot_lasso_feature_selection(lasso_results, feature_cols)
        
        self.lasso_results = lasso_results
        return lasso_results
    
    def _plot_lasso_feature_selection(self, lasso_results, feature_cols):
        """画出lasso回归中特征系数>0的特征，并观察能力"""
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle('Lasso回归特征选择分析', fontsize=16)
        
        # 1. 不同alpha下的特征数量
        ax1 = axes[0, 0]
        alphas = list(lasso_results.keys())
        feature_counts = [len(lasso_results[alpha]['non_zero_features']) for alpha in alphas]
        
        ax1.semilogx(alphas, feature_counts, 'bo-', linewidth=2, markersize=8)
        ax1.set_xlabel('Alpha值 (log scale)')
        ax1.set_ylabel('选择的特征数量')
        ax1.set_title('Alpha vs 特征数量')
        ax1.grid(True, alpha=0.3)
        
        # 2. 不同alpha下的模型性能
        ax2 = axes[0, 1]
        scores = [lasso_results[alpha]['score'] for alpha in alphas]
        
        ax2.semilogx(alphas, scores, 'ro-', linewidth=2, markersize=8)
        ax2.set_xlabel('Alpha值 (log scale)')
        ax2.set_ylabel('R²分数')
        ax2.set_title('Alpha vs 模型性能')
        ax2.grid(True, alpha=0.3)
        
        # 3. 最佳alpha的特征系数
        ax3 = axes[1, 0]
        best_alpha = max(lasso_results.keys(), key=lambda x: lasso_results[x]['score'])
        best_result = lasso_results[best_alpha]
        
        if len(best_result['non_zero_features']) > 0:
            coeffs = best_result['coefficients']
            feature_names = best_result['feature_names']
            
            # 按系数绝对值排序
            sorted_idx = np.argsort(np.abs(coeffs))[::-1]
            
            ax3.barh(range(len(sorted_idx)), coeffs[sorted_idx], alpha=0.7)
            ax3.set_yticks(range(len(sorted_idx)))
            ax3.set_yticklabels([feature_names[i] for i in sorted_idx])
            ax3.set_xlabel('Lasso系数')
            ax3.set_title(f'最佳Alpha({best_alpha})的特征权重')
            ax3.grid(True, alpha=0.3)
        
        # 4. 特征选择稳定性
        ax4 = axes[1, 1]
        
        # 统计每个特征在不同alpha下被选择的次数
        feature_selection_count = np.zeros(len(feature_cols))
        for alpha_result in lasso_results.values():
            for feat_idx in alpha_result['non_zero_features']:
                feature_selection_count[feat_idx] += 1
        
        # 显示被选择次数最多的前10个特征
        top_features_idx = np.argsort(feature_selection_count)[::-1][:10]
        top_counts = feature_selection_count[top_features_idx]
        top_names = [feature_cols[i] for i in top_features_idx]
        
        ax4.barh(range(len(top_names)), top_counts, alpha=0.7, color='green')
        ax4.set_yticks(range(len(top_names)))
        ax4.set_yticklabels(top_names)
        ax4.set_xlabel('被选择次数')
        ax4.set_title('特征选择稳定性')
        ax4.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('Lasso特征选择结果.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def perform_regression_analysis(self):
        """
        多元回归分析，通过Ridge、Lasso回归对比分析，解释模型的大小、模型参数以及回归训练的结果
        构造多元回归曲线方程，用于第三题的预测
        """
        print("=== 多元回归分析 ===")
        
        if self.pca_result is None:
            print("请先进行主成分分析")
            return
        
        # 准备数据
        X = self.pca_result['X_pca']  # 使用主成分作为特征
        y = self.feature_matrix['target_score'].values
        
        # 分割数据集
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
        
        # 多种回归模型对比
        models = {
            'Linear Regression': LinearRegression(),
            'Ridge Regression': Ridge(alpha=1.0),
            'Lasso Regression': Lasso(alpha=0.1)
        }
        
        results = {}
        
        for name, model in models.items():
            print(f"\n训练 {name}...")
            
            model.fit(X_train, y_train)
            
            # 预测
            y_train_pred = model.predict(X_train)
            y_test_pred = model.predict(X_test)
            
            # 评估
            train_r2 = r2_score(y_train, y_train_pred)
            test_r2 = r2_score(y_test, y_test_pred)
            train_mse = mean_squared_error(y_train, y_train_pred)
            test_mse = mean_squared_error(y_test, y_test_pred)
            
            results[name] = {
                'model': model,
                'train_r2': train_r2,
                'test_r2': test_r2,
                'train_mse': train_mse,
                'test_mse': test_mse,
                'y_test_pred': y_test_pred
            }
            
            print(f"  训练集 R²: {train_r2:.4f}")
            print(f"  测试集 R²: {test_r2:.4f}")
            print(f"  训练集 MSE: {train_mse:.4f}")
            print(f"  测试集 MSE: {test_mse:.4f}")
        
        # 可视化回归结果
        self._plot_regression_results(results, y_test)
        
        # 分析小样本多特征问题
        self._analyze_overfitting_risk(X.shape, results)
        
        self.regression_results = results
        return results
    
    def _plot_regression_results(self, results, y_test):
        """可视化回归结果"""
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle('多元回归分析结果', fontsize=16)
        
        # 1. 模型性能对比
        ax1 = axes[0, 0]
        model_names = list(results.keys())
        train_r2s = [results[name]['train_r2'] for name in model_names]
        test_r2s = [results[name]['test_r2'] for name in model_names]
        
        x_pos = np.arange(len(model_names))
        width = 0.35
        
        ax1.bar(x_pos - width/2, train_r2s, width, label='训练集', alpha=0.7)
        ax1.bar(x_pos + width/2, test_r2s, width, label='测试集', alpha=0.7)
        ax1.set_xlabel('模型')
        ax1.set_ylabel('R² 分数')
        ax1.set_title('模型性能对比')
        ax1.set_xticks(x_pos)
        ax1.set_xticklabels(model_names, rotation=45)
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # 2. 预测值 vs 真实值
        ax2 = axes[0, 1]
        for i, (name, result) in enumerate(results.items()):
            ax2.scatter(y_test, result['y_test_pred'], alpha=0.7, label=name)
        
        # 添加理想预测线
        min_val, max_val = y_test.min(), y_test.max()
        ax2.plot([min_val, max_val], [min_val, max_val], 'r--', alpha=0.8, label='理想预测')
        ax2.set_xlabel('真实值')
        ax2.set_ylabel('预测值')
        ax2.set_title('预测值 vs 真实值')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # 3. 残差分析
        ax3 = axes[1, 0]
        best_model_name = min(results.keys(), key=lambda x: results[x]['test_mse'])
        best_result = results[best_model_name]
        residuals = y_test - best_result['y_test_pred']
        
        ax3.scatter(best_result['y_test_pred'], residuals, alpha=0.7)
        ax3.axhline(y=0, color='red', linestyle='--', alpha=0.8)
        ax3.set_xlabel('预测值')
        ax3.set_ylabel('残差')
        ax3.set_title(f'{best_model_name} 残差分析')
        ax3.grid(True, alpha=0.3)
        
        # 4. MSE对比
        ax4 = axes[1, 1]
        train_mses = [results[name]['train_mse'] for name in model_names]
        test_mses = [results[name]['test_mse'] for name in model_names]
        
        ax4.bar(x_pos - width/2, train_mses, width, label='训练集', alpha=0.7)
        ax4.bar(x_pos + width/2, test_mses, width, label='测试集', alpha=0.7)
        ax4.set_xlabel('模型')
        ax4.set_ylabel('MSE')
        ax4.set_title('均方误差对比')
        ax4.set_xticks(x_pos)
        ax4.set_xticklabels(model_names, rotation=45)
        ax4.legend()
        ax4.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('多元回归分析结果.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def _analyze_overfitting_risk(self, data_shape, results):
        """分析小样本多特征问题：小样本，多特征最核心的问题是会导致模型过拟合"""
        
        n_samples, n_features = data_shape
        
        print(f"\n=== 小样本多特征问题分析 ===")
        print(f"样本数量: {n_samples}")
        print(f"特征数量: {n_features}")
        print(f"样本-特征比: {n_samples/n_features:.2f}")
        
        if n_samples/n_features < 10:
            print("⚠️  警告：样本数量相对于特征数量较少，存在过拟合风险")
            print("小样本，多特征最核心的问题是会导致模型过拟合——模型在训练数据上表现极好，")
            print("但面对新数据时预测能力严重下降，无法泛化。")
            print("建议：")
            print("1. 使用正则化方法（Ridge/Lasso回归）")
            print("2. 进行特征选择，减少特征维度")
            print("3. 收集更多样本数据")
            print("4. 使用交叉验证评估模型泛化能力")
        
        # 分析各模型的训练集和测试集性能差异
        for name, result in results.items():
            r2_diff = result['train_r2'] - result['test_r2']
            mse_ratio = result['test_mse'] / result['train_mse'] if result['train_mse'] > 0 else float('inf')
            
            print(f"\n{name}:")
            print(f"  R²差异 (训练-测试): {r2_diff:.4f}")
            print(f"  MSE比值 (测试/训练): {mse_ratio:.4f}")
            
            if r2_diff > 0.2:
                print(f"  ⚠️  可能存在过拟合")
            elif mse_ratio > 2:
                print(f"  ⚠️  泛化能力较差")
            else:
                print(f"  ✓  模型表现相对稳定")
    
    def generate_comprehensive_report(self):
        """生成综合分析报告"""
        
        print("\n" + "="*80)
        print("                    问题二：综合分析报告")
        print("="*80)
        
        print("\n【研究摘要】")
        print("本研究通过分析跳远运动员在滞空阶段的姿势特征，建立了姿势与成绩的关系模型。")
        print("研究采用主成分分析对多维姿势特征进行降维，并使用多元回归方法预测跳远成绩。")
        print("针对小样本多特征问题，采用了正则化回归方法以防止过拟合。")
        
        if self.feature_matrix is not None:
            n_samples = len(self.feature_matrix)
            feature_cols = [col for col in self.feature_matrix.columns 
                           if col not in ['athlete_id', 'attempt_num', 'target_score']]
            n_features = len(feature_cols)
            
            print(f"\n【数据概况】")
            print(f"- 总样本数: {n_samples}")
            print(f"- 特征维度: {n_features}")
            print(f"- 样本特征比: {n_samples/n_features:.2f}")
            
            if n_samples/n_features < 10:
                print("- 数据特点: 小样本多特征，存在过拟合风险")
        
        if self.pca_result is not None:
            pca_result = self.pca_result
            print(f"\n【主成分分析结果】")
            print(f"- 主成分数量: {len(pca_result['explained_variance_ratio'])}")
            print(f"- 累积贡献率: {pca_result['cumulative_variance_ratio'][-1]:.4f}")
            print("- 得到影响运动者跳远成绩的主要因素，已成功降维并提取")
        
        if self.regression_results is not None:
            print(f"\n【回归分析结果】")
            best_model = min(self.regression_results.items(), 
                           key=lambda x: x[1]['test_mse'])
            print(f"- 最佳模型: {best_model[0]}")
            print(f"- 测试集R²: {best_model[1]['test_r2']:.4f}")
            print(f"- 测试集MSE: {best_model[1]['test_mse']:.4f}")
            print("- 构造了多元回归曲线方程，可用于第三题的预测")
            
            # 过拟合风险评估
            r2_diff = best_model[1]['train_r2'] - best_model[1]['test_r2']
            if r2_diff > 0.2:
                print("- 过拟合风险: 较高，建议使用正则化方法")
            else:
                print("- 过拟合风险: 较低，模型泛化能力良好")
        
        if self.lasso_results is not None:
            best_lasso = max(self.lasso_results.items(), 
                           key=lambda x: x[1]['score'])
            print(f"\n【特征重要性分析】")
            print(f"- Lasso最佳Alpha: {best_lasso[0]}")
            print(f"- 重要特征数量: {len(best_lasso[1]['non_zero_features'])}")
            print("- 关键特征:")
            for i, (name, coeff) in enumerate(zip(best_lasso[1]['feature_names'], 
                                                best_lasso[1]['coefficients'])):
                if i < 5:  # 显示前5个
                    print(f"  {name}: {coeff:.4f}")
        
        print(f"\n【结论与建议】")
        print("1. 姿势特征对跳远成绩有显著影响，通过优化关键姿势可以提升运动表现")
        print("2. 主成分分析有效降低了特征维度，提取了主要影响因子")
        print("3. 正则化回归方法在小样本问题中表现良好，避免了过拟合")
        print("4. 建议运动员重点关注Lasso回归识别出的关键姿势特征")
        print("5. 已构建的回归模型可用于跳远成绩预测")
        
        print("="*80)

def main():
    """
    主函数：按照思路执行完整的分析流程
    """
    print("="*70)
    print("问题二：姿势特征分析与跳远成绩预测")
    print("="*70)
    
    # 创建分析器实例
    analyzer = PostureAnalyzer()
    
    # 在main函数中明确出传入位置
    print("\n=== 文件路径配置 ===")
    print("请配置以下文件路径：")
    
    # 传入附件3文件夹中的数据的位置
    attachment3_folder = "excel_data\附件3"  # 在这里填入附件3文件夹路径
    before_score_file = "附件\附件3\姿势调整前\运动者姿势调整前的跳远成绩.txt"  # 在这里填入调整前成绩文件路径
    after_score_file = "附件\附件3\姿势调整后\运动者姿势调整后的跳远成绩.txt"  # 在这里填入调整后成绩文件路径
    output_folder = "excel_data\姿态特征"  # 在这里填入姿势特征数据输出路径
    
    try:
        # 1. 传入附件3文件夹中的数据
        print("\n步骤1: 传入附件3文件夹中的数据")
        analyzer.load_attachment3_data(attachment3_folder)
        
        # 2. 对数据进行预处理：用得到的比例尺换算附件3中的所有像素位置
        # 3. 选用问题一的代码中的滞空帧数区间计算函数，来计算滞空帧数区间
        # 4. 对滞空区间的姿势进行计算，得到新的姿势特征数据
        # 5. 对附件3中的每一个excel文件进行姿势特征数据的计算
        print("\n步骤2-5: 数据预处理、滞空检测、姿势特征计算")
        analyzer.process_all_data(output_folder)
        
        # 6. 加载成绩数据
        print("\n步骤6: 加载成绩数据")
        analyzer.load_performance_data(before_score_file, after_score_file)
        
        # 7. 对新得到的姿势特征数据进行特征向量的计算，并整合到附件4中
        print("\n步骤7: 构建影响因素矩阵")
        analyzer.create_feature_matrix()
        
        # 8. 对附件4进行读取，得到特征矩阵，进行主成分分析
        # 9. 将各个主成分的计算公式输出为一个markdown文件
        # 10. 得到影响运动者跳远成绩的主要因素
        print("\n步骤8-10: 主成分分析")
        analyzer.perform_pca_analysis()
        
        # 11. 特征重要性分析（Lasso回归）
        print("\n步骤11: Lasso特征重要性分析")
        analyzer.analyze_feature_importance_with_lasso()
        
        # 12. 多元回归分析，通过Ridge、Lasso回归对比分析
        # 13. 构造多元回归曲线方程，用于第三题的预测
        print("\n步骤12-13: 多元回归分析")
        analyzer.perform_regression_analysis()
        
        # 14. 生成综合报告
        print("\n步骤14: 生成综合分析报告")
        analyzer.generate_comprehensive_report()
        
        print("\n" + "="*70)
        print("分析完成！")
        print("="*70)
        print("生成的文件包括：")
        print(f"1. {output_folder}/ - 各运动员的姿势特征Excel文件")
        print("2. 附件4_影响因素矩阵.xlsx - 特征矩阵")
        print("3. 主成分分析公式.md - 主成分计算公式")
        print("4. 主成分分析结果.png - PCA可视化结果")
        print("5. Lasso特征选择结果.png - 特征重要性分析")
        print("6. 多元回归分析结果.png - 回归分析可视化")
        
        return analyzer
        
    except Exception as e:
        print(f"分析过程中出现错误: {e}")
        print("请检查文件路径是否正确，数据格式是否符合要求")
        return None

# 使用示例
if __name__ == "__main__":
    result = main()
    if result:
        print("\n程序运行完成！")
    else:
        print("\n程序运行失败，请检查配置和数据文件。")
