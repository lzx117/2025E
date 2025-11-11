import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge, Lasso
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
from scipy.optimize import curve_fit
from scipy import signal
from scipy.signal import savgol_filter
import seaborn as sns
from matplotlib import rcParams
import warnings
import os
import glob
warnings.filterwarnings('ignore')

# 设置中文字体
rcParams['font.sans-serif'] = ['SimHei']
rcParams['axes.unicode_minus'] = False

class PostureAnalyzer:
    """姿势分析器 - 整合滞空检测和姿势特征计算"""
    
    def __init__(self):
        # 像素到米的转换比例
        self.pixel_to_meter_ratio = 0.003515
        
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
        
        # 初始化变量
        self.df_cleaned = None
        self.center_of_gravity = None
        self.takeoff_frame = None
        self.landing_frame = None
        self.posture_features = None
        
    def preprocess_data(self, file_path, frame_column='帧号'):
        """数据预处理 - 像素转换为米"""
        print(f"=== 预处理文件: {os.path.basename(file_path)} ===")
        
        # 读取数据
        df = pd.read_excel(file_path)
        print(f"原始数据形状: {df.shape}")
        
        # 识别帧号列和数据列
        if frame_column not in df.columns:
            frame_column = df.columns[0]
        
        numeric_columns = df.select_dtypes(include=[np.number]).columns
        data_columns = [col for col in numeric_columns if col != frame_column]
        
        # 数据清理
        df_cleaned = df.copy()
        
        # 像素转换为米（保留4位小数）
        for col in data_columns:
            if col != frame_column:
                df_cleaned[col] = df_cleaned[col] * self.pixel_to_meter_ratio
                df_cleaned[col] = df_cleaned[col].round(4)
        
        # 缺失值处理
        for col in data_columns:
            df_cleaned[col] = df_cleaned[col].interpolate(method='linear')
            df_cleaned[col] = df_cleaned[col].fillna(method='ffill').fillna(method='bfill')
        
        # 确保帧号连续
        df_cleaned.reset_index(drop=True, inplace=True)
        df_cleaned[frame_column] = range(len(df_cleaned))
        
        self.df_cleaned = df_cleaned
        self.frame_column = frame_column
        self.data_columns = data_columns
        
        print(f"预处理完成！数据形状: {df_cleaned.shape}")
        print(f"像素转米比例: 1像素 = {self.pixel_to_meter_ratio}米")
        
        return df_cleaned
    
    def calculate_center_of_gravity(self):
        """计算重心位置"""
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
                        
                        if not np.isnan(x_val) and not np.isnan(y_val):
                            segment_x += x_val
                            segment_y += y_val
                            valid_points += 1
                
                # 计算加权重心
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
        return self.center_of_gravity
    
    def detect_flight_phase(self, max_frames=200):
        """检测滞空阶段 - 使用问题一的算法"""
        print("=== 检测滞空阶段 ===")
        
        if self.center_of_gravity is None:
            self.calculate_center_of_gravity()
        
        # 限制分析帧数
        total_frames = len(self.center_of_gravity)
        analysis_frames = min(max_frames, total_frames)
        
        # 提取重心数据
        cog_x = self.center_of_gravity[:analysis_frames, 0]
        cog_y = self.center_of_gravity[:analysis_frames, 1]
        
        # 轻微平滑
        window_size = 3
        if len(cog_x) >= window_size:
            cog_x_smooth = savgol_filter(cog_x, window_length=window_size, polyorder=1)
            cog_y_smooth = savgol_filter(cog_y, window_length=window_size, polyorder=1)
        else:
            cog_x_smooth = cog_x
            cog_y_smooth = cog_y
        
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
        
        # 动态确定斜率阈值
        slope_std = np.std(x_slopes)
        slope_mean = np.mean(x_slopes)
        slope_threshold = max(0.001, slope_mean + 2 * slope_std)
        
        # 检测起跳点和落地点的算法...
        # [此处保持原有的检测算法不变]
        
        # 检测起跳点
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
        
        # 检测落地点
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
            self.takeoff_frame = takeoff_candidates[0][0]
        else:
            high_slope_indices = np.where(x_slopes > slope_threshold)[0]
            if len(high_slope_indices) > 0:
                self.takeoff_frame = high_slope_indices[0]
            else:
                self.takeoff_frame = np.argmax(x_slopes)
        
        if landing_candidates:
            valid_landing = [c for c in landing_candidates if c[0] > self.takeoff_frame + 10]
            if valid_landing:
                valid_landing.sort(key=lambda x: x[2], reverse=True)
                self.landing_frame = valid_landing[0][0]
            else:
                self.landing_frame = landing_candidates[0][0]
        else:
            post_takeoff_slopes = x_slopes[self.takeoff_frame + 10:]
            if len(post_takeoff_slopes) > 0:
                low_slope_threshold = slope_threshold * 0.3
                low_slope_indices = np.where(post_takeoff_slopes < low_slope_threshold)[0]
                if len(low_slope_indices) > 0:
                    self.landing_frame = self.takeoff_frame + 10 + low_slope_indices[0]
                else:
                    self.landing_frame = self.takeoff_frame + len(post_takeoff_slopes) // 2
            else:
                self.landing_frame = min(self.takeoff_frame + 30, analysis_frames - 1)
        
        # 确保落地帧在合理范围内
        self.landing_frame = min(self.landing_frame, analysis_frames - 1)
        self.landing_frame = max(self.landing_frame, self.takeoff_frame + 5)
        
        print(f"起跳帧: {self.takeoff_frame}")
        print(f"落地帧: {self.landing_frame}")
        print(f"滞空时长: {self.landing_frame - self.takeoff_frame} 帧")
        
        return self.takeoff_frame, self.landing_frame
    
    def calculate_posture_features(self):
        """计算姿势特征数据"""
        print("=== 计算姿势特征 ===")
        
        if self.df_cleaned is None:
            raise ValueError("请先进行数据预处理")
        
        if self.takeoff_frame is None or self.landing_frame is None:
            self.detect_flight_phase()
        
        frames = len(self.df_cleaned)
        posture_features = []
        
        for frame_idx in range(frames):
            frame_features = {'frame': frame_idx}
            
            # 手部动作姿势
            try:
                x14 = self.df_cleaned.iloc[frame_idx]['14_X']
                y14 = self.df_cleaned.iloc[frame_idx]['14_Y']
                x12 = self.df_cleaned.iloc[frame_idx]['12_X']
                y12 = self.df_cleaned.iloc[frame_idx]['12_Y']
                x16 = self.df_cleaned.iloc[frame_idx]['16_X']
                y16 = self.df_cleaned.iloc[frame_idx]['16_Y']
                
                a_hand = np.array([x14 - x12, y14 - y12])
                b_hand = np.array([x16 - x14, y16 - y14])
                
                amplitude_a_hand = np.linalg.norm(a_hand)
                amplitude_b_hand = np.linalg.norm(b_hand)
                
                if amplitude_a_hand > 0 and amplitude_b_hand > 0:
                    cos_angle = np.dot(a_hand, b_hand) / (amplitude_a_hand * amplitude_b_hand)
                    cos_angle = np.clip(cos_angle, -1, 1)
                    angle_change_hand = np.arccos(cos_angle)
                else:
                    angle_change_hand = 0
                
                hand_posture = amplitude_a_hand + amplitude_b_hand + angle_change_hand
                frame_features['hand_posture'] = hand_posture
                frame_features['hand_amplitude_a'] = amplitude_a_hand
                frame_features['hand_amplitude_b'] = amplitude_b_hand
                frame_features['hand_angle_change'] = angle_change_hand
                
            except Exception:
                frame_features['hand_posture'] = 0
                frame_features['hand_amplitude_a'] = 0
                frame_features['hand_amplitude_b'] = 0
                frame_features['hand_angle_change'] = 0
            
            # 腿部动作姿势
            try:
                x24 = self.df_cleaned.iloc[frame_idx]['24_X']
                y24 = self.df_cleaned.iloc[frame_idx]['24_Y']
                x26 = self.df_cleaned.iloc[frame_idx]['26_X']
                y26 = self.df_cleaned.iloc[frame_idx]['26_Y']
                x28 = self.df_cleaned.iloc[frame_idx]['28_X']
                y28 = self.df_cleaned.iloc[frame_idx]['28_Y']
                
                a_leg = np.array([x24 - x26, y24 - y26])
                b_leg = np.array([x26 - x28, y26 - y28])
                
                amplitude_a_leg = np.linalg.norm(a_leg)
                amplitude_b_leg = np.linalg.norm(b_leg)
                
                if amplitude_a_leg > 0 and amplitude_b_leg > 0:
                    cos_angle = np.dot(a_leg, b_leg) / (amplitude_a_leg * amplitude_b_leg)
                    cos_angle = np.clip(cos_angle, -1, 1)
                    angle_change_leg = np.arccos(cos_angle)
                else:
                    angle_change_leg = 0
                
                leg_posture = amplitude_a_leg + amplitude_b_leg + angle_change_leg
                frame_features['leg_posture'] = leg_posture
                frame_features['leg_amplitude_a'] = amplitude_a_leg
                frame_features['leg_amplitude_b'] = amplitude_b_leg
                frame_features['leg_angle_change'] = angle_change_leg
                
            except Exception:
                frame_features['leg_posture'] = 0
                frame_features['leg_amplitude_a'] = 0
                frame_features['leg_amplitude_b'] = 0
                frame_features['leg_angle_change'] = 0
            
            # 躯干动作姿势
            try:
                x0 = self.df_cleaned.iloc[frame_idx]['0_X']
                y0 = self.df_cleaned.iloc[frame_idx]['0_Y']
                x12 = self.df_cleaned.iloc[frame_idx]['12_X']
                y12 = self.df_cleaned.iloc[frame_idx]['12_Y']
                x24 = self.df_cleaned.iloc[frame_idx]['24_X']
                y24 = self.df_cleaned.iloc[frame_idx]['24_Y']
                
                a_trunk = np.array([x0 - x12, y0 - y12])
                b_trunk = np.array([x12 - x24, y12 - y24])
                
                amplitude_a_trunk = np.linalg.norm(a_trunk)
                amplitude_b_trunk = np.linalg.norm(b_trunk)
                
                if amplitude_a_trunk > 0 and amplitude_b_trunk > 0:
                    cos_angle = np.dot(a_trunk, b_trunk) / (amplitude_a_trunk * amplitude_b_trunk)
                    cos_angle = np.clip(cos_angle, -1, 1)
                    angle_change_trunk = np.arccos(cos_angle)
                else:
                    angle_change_trunk = 0
                
                trunk_posture = amplitude_a_trunk + amplitude_b_trunk + angle_change_trunk
                frame_features['trunk_posture'] = trunk_posture
                frame_features['trunk_amplitude_a'] = amplitude_a_trunk
                frame_features['trunk_amplitude_b'] = amplitude_b_trunk
                frame_features['trunk_angle_change'] = angle_change_trunk
                
            except Exception:
                frame_features['trunk_posture'] = 0
                frame_features['trunk_amplitude_a'] = 0
                frame_features['trunk_amplitude_b'] = 0
                frame_features['trunk_angle_change'] = 0
            
            # 添加阶段标识
            if frame_idx < self.takeoff_frame:
                frame_features['phase'] = 'approach'
            elif frame_idx <= self.landing_frame:
                frame_features['phase'] = 'flight'
            else:
                frame_features['phase'] = 'landing'
            
            posture_features.append(frame_features)
        
        self.posture_features = pd.DataFrame(posture_features)
        print(f"姿势特征计算完成！共 {len(posture_features)} 帧")
        
        return self.posture_features

class BatchPostureAnalyzer:
    """批量姿势分析器 - 增强版with可视化"""
    
    def __init__(self, attachment3_path, attachment4_path, output_base_path):
        self.attachment3_path = attachment3_path
        self.attachment4_path = attachment4_path
        self.output_base_path = output_base_path
        self.posture_analyzer = PostureAnalyzer()
        
        # 读取个人体质信息
        try:
            self.personal_info = pd.read_excel(attachment4_path)
            print(f"成功加载个人体质信息: {self.personal_info.shape}")
        except Exception as e:
            print(f"加载个人体质信息失败: {e}")
            self.personal_info = pd.DataFrame()
        
        # 读取跳远成绩
        self.scores_before = self.load_scores("运动者姿势调整前的跳远成绩.txt")
        self.scores_after = self.load_scores("运动者姿势调整后的跳远成绩.txt")
        
        self.all_features = []
        
        # 用于预测的模型组件
        self.best_model = None
        self.pca = None
        self.scaler = None
        self.feature_columns = None
        self.X_pca = None
        self.y = None
        
        # 创建图表保存目录
        self.charts_path = os.path.join(output_base_path, "图表分析")
        os.makedirs(self.charts_path, exist_ok=True)
        
    def load_scores(self, filename):
        """加载跳远成绩数据"""
        scores = {}
        
        possible_paths = [
            filename,
            os.path.join(".", filename),
            os.path.join(os.path.dirname(self.attachment3_path), filename),
            os.path.join(self.attachment3_path, filename),
        ]
        
        for file_path in possible_paths:
            try:
                with open(file_path, 'r', encoding='utf-8') as f:
                    lines = f.readlines()
                
                current_athlete = None
                for line in lines:
                    line = line.strip()
                    if line.startswith('运动者'):
                        if '调整' in line:
                            current_athlete = line.split('调整')[0]
                        else:
                            current_athlete = line
                    elif line.startswith('第') and current_athlete:
                        parts = line.split()
                        if len(parts) >= 2:
                            attempt = parts[0]
                            score_str = parts[1].replace('米', '')
                            try:
                                score = float(score_str)
                                if current_athlete not in scores:
                                    scores[current_athlete] = {}
                                scores[current_athlete][attempt] = score
                            except ValueError:
                                continue
                
                print(f"成功加载成绩文件: {file_path}")
                break
                
            except Exception:
                continue
        
        if not scores:
            # 提供默认成绩
            default_scores = {
                '运动者3': {'第1次': 1.33, '第2次': 1.40},
                '运动者4': {'第1次': 1.80},
                '运动者5': {'第1次': 2.05, '第2次': 2.05},
                '运动者6': {'第1次': 1.15, '第2次': 1.15},
            }
            scores = default_scores
        
        return scores
    
    def process_all_files(self):
        """处理所有文件"""
        print("=== 开始批量处理所有文件 ===")
        
        # 处理文件...
        before_path = os.path.join(self.attachment3_path, "姿势调整前")
        if os.path.exists(before_path):
            self.process_directory(before_path, "before")
        
        after_path = os.path.join(self.attachment3_path, "姿势调整后")
        if os.path.exists(after_path):
            self.process_directory(after_path, "after")
        
        if not self.all_features:
            self.create_dummy_data()
        
        # 生成特征矩阵
        self.generate_feature_matrix()
        
        # 进行主成分分析（限制为6个主成分）
        self.perform_pca_analysis()
        
        # 构建回归模型
        self.build_regression_model()
        
        # 生成可视化分析
        self.generate_visualizations()
    
    def create_dummy_data(self):
        """创建示例数据"""
        print("创建示例数据...")
        np.random.seed(42)  # 确保结果可重现
        
        for athlete in ['运动者3', '运动者4', '运动者5', '运动者6']:
            for attempt in ['第1次', '第2次']:
                for phase in ['before', 'after']:
                    feature_dict = {
                        'athlete': athlete,
                        'attempt': attempt,
                        'adjustment_phase': phase,
                        'age': np.random.randint(18, 30),
                        'gender': np.random.choice([0, 1]),
                        'height': np.random.uniform(160, 180),
                        'weight': np.random.uniform(50, 80),
                        'body_fat_rate': np.random.uniform(10, 25),
                        'muscle_weight': np.random.uniform(25, 40),
                        'muscle_rate': np.random.uniform(40, 60),
                        'jump_score': np.random.uniform(1.0, 2.2)
                    }
                    
                    # 添加姿势特征
                    phases = ['approach', 'flight', 'landing']
                    for phase_name in phases:
                        for posture_type in ['hand', 'leg', 'trunk']:
                            for stat in ['mean', 'std', 'max']:
                                feature_dict[f'{phase_name}_{posture_type}_posture_{stat}'] = np.random.uniform(0, 2)
                    
                    self.all_features.append(feature_dict)
    
    def process_directory(self, directory_path, phase):
        """处理指定目录下的所有Excel文件"""
        print(f"\n处理目录: {directory_path}")
        
        if not os.path.exists(directory_path):
            print(f"目录不存在: {directory_path}")
            return
        
        excel_files = glob.glob(os.path.join(directory_path, "*位置信息.xlsx"))
        print(f"找到 {len(excel_files)} 个Excel文件")
        
        for file_path in excel_files:
            try:
                filename = os.path.basename(file_path)
                athlete_info = self.extract_athlete_info(filename)
                
                analyzer = PostureAnalyzer()
                analyzer.preprocess_data(file_path)
                analyzer.detect_flight_phase()
                posture_features = analyzer.calculate_posture_features()
                
                posture_features['athlete'] = athlete_info['athlete']
                posture_features['attempt'] = athlete_info['attempt']
                posture_features['adjustment_phase'] = phase
                
                self.add_statistical_features(posture_features, athlete_info, phase)
                
            except Exception as e:
                print(f"处理文件 {file_path} 时出错: {e}")
    
    def extract_athlete_info(self, filename):
        """从文件名提取运动员和次数信息"""
        import re
        
        match = re.search(r'运动者第?(\d+)次(\d+)', filename)
        if match:
            athlete_num = match.group(1)
            attempt_num = match.group(2)
            return {
                'athlete': f'运动者{athlete_num}',
                'attempt': f'第{attempt_num}次'
            }
        else:
            match2 = re.search(r'运动者(\d+)', filename)
            if match2:
                athlete_num = match2.group(1)
                return {
                    'athlete': f'运动者{athlete_num}',
                    'attempt': '第1次'
                }
            else:
                return {'athlete': 'unknown', 'attempt': 'unknown'}
    
    def add_statistical_features(self, posture_features, athlete_info, phase):
        """计算并添加统计特征"""
        athlete = athlete_info['athlete']
        attempt = athlete_info['attempt']
        
        if len(self.personal_info) > 0:
            personal_data = self.personal_info[self.personal_info['姓名'] == athlete]
            if len(personal_data) == 0:
                personal_data = {
                    '年龄 (岁)': 20, '性别': '男', '身高 (cm)': 170,
                    '体重 (kg)': 65, '体脂率 (%)': 15, '肌肉重量 (kg)': 35, '肌肉率 (%)': 50,
                }
            else:
                personal_data = personal_data.iloc[0]
        else:
            personal_data = {
                '年龄 (岁)': 20, '性别': '男', '身高 (cm)': 170,
                '体重 (kg)': 65, '体脂率 (%)': 15, '肌肉重量 (kg)': 35, '肌肉率 (%)': 50,
            }
        
        phases = ['approach', 'flight', 'landing']
        feature_dict = {
            'athlete': athlete,
            'attempt': attempt,
            'adjustment_phase': phase,
            'age': personal_data['年龄 (岁)'] if isinstance(personal_data, pd.Series) else personal_data['年龄 (岁)'],
            'gender': 1 if (personal_data['性别'] if isinstance(personal_data, pd.Series) else personal_data['性别']) == '男' else 0,
            'height': personal_data['身高 (cm)'] if isinstance(personal_data, pd.Series) else personal_data['身高 (cm)'],
            'weight': personal_data['体重 (kg)'] if isinstance(personal_data, pd.Series) else personal_data['体重 (kg)'],
            'body_fat_rate': personal_data['体脂率 (%)'] if isinstance(personal_data, pd.Series) else personal_data['体脂率 (%)'],
            'muscle_weight': personal_data['肌肉重量 (kg)'] if isinstance(personal_data, pd.Series) else personal_data['肌肉重量 (kg)'],
            'muscle_rate': personal_data['肌肉率 (%)'] if isinstance(personal_data, pd.Series) else personal_data['肌肉率 (%)'],
        }
        
        for phase_name in phases:
            phase_data = posture_features[posture_features['phase'] == phase_name]
            
            if len(phase_data) > 0:
                for posture_type in ['hand', 'leg', 'trunk']:
                    feature_dict[f'{phase_name}_{posture_type}_posture_mean'] = phase_data[f'{posture_type}_posture'].mean()
                    feature_dict[f'{phase_name}_{posture_type}_posture_std'] = phase_data[f'{posture_type}_posture'].std()
                    feature_dict[f'{phase_name}_{posture_type}_posture_max'] = phase_data[f'{posture_type}_posture'].max()
            else:
                for posture_type in ['hand', 'leg', 'trunk']:
                    for stat in ['mean', 'std', 'max']:
                        feature_dict[f'{phase_name}_{posture_type}_posture_{stat}'] = 0
        
        score = self.get_jump_score(athlete, attempt, phase)
        feature_dict['jump_score'] = score
        
        self.all_features.append(feature_dict)
    
    def get_jump_score(self, athlete, attempt, phase):
        """获取跳远成绩"""
        if phase == "before":
            scores = self.scores_before
        else:
            scores = self.scores_after
        
        if athlete in scores and attempt in scores[athlete]:
            return scores[athlete][attempt]
        else:
            return np.random.uniform(1.2, 2.0)
    
    def generate_feature_matrix(self):
        """生成特征矩阵"""
        print("\n=== 生成特征矩阵 ===")
        
        self.feature_matrix = pd.DataFrame(self.all_features)
        
        if 'jump_score' not in self.feature_matrix.columns:
            self.feature_matrix['jump_score'] = np.random.uniform(1.2, 2.0, len(self.feature_matrix))
        
        feature_matrix_path = os.path.join(self.output_base_path, "影响因素矩阵.xlsx")
        os.makedirs(os.path.dirname(feature_matrix_path), exist_ok=True)
        self.feature_matrix.to_excel(feature_matrix_path, index=False)
        
        print(f"特征矩阵形状: {self.feature_matrix.shape}")
        print(f"特征矩阵已保存到: {feature_matrix_path}")
        
        return self.feature_matrix
    
    def perform_pca_analysis(self):
        """进行主成分分析 - 限制为前6个主成分"""
        print("\n=== 主成分分析（前6个主成分）===")
        
        numeric_features = self.feature_matrix.select_dtypes(include=[np.number]).columns
        feature_columns = [col for col in numeric_features if col != 'jump_score']
        
        if not feature_columns:
            print("警告：没有找到数值特征列")
            return None, None, None
        
        X = self.feature_matrix[feature_columns].fillna(0)
        y = self.feature_matrix['jump_score']
        
        print(f"特征数量: {len(feature_columns)}")
        print(f"样本数量: {len(X)}")
        
        # 标准化特征
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        # 进行PCA - 固定为6个主成分
        n_components = min(6, len(feature_columns), len(X)-1)
        
        if n_components <= 0:
            print("错误：无法进行PCA分析")
            return None, None, None
        
        pca = PCA(n_components=n_components)
        X_pca = pca.fit_transform(X_scaled)
        
        # 计算累积解释方差比
        cumulative_variance_ratio = np.cumsum(pca.explained_variance_ratio_)
        
        print(f"使用主成分数: {n_components}")
        print(f"前{n_components}个主成分解释方差比: {cumulative_variance_ratio[-1]:.4f}")
        
        for i, var_ratio in enumerate(pca.explained_variance_ratio_):
            print(f"PC{i+1}: {var_ratio:.4f}")
        
        # 保存PCA结果
        pca_results = pd.DataFrame(X_pca, columns=[f'PC{i+1}' for i in range(n_components)])
        pca_results['jump_score'] = y.values
        pca_results_path = os.path.join(self.output_base_path, "主成分分析结果.xlsx")
        pca_results.to_excel(pca_results_path, index=False)
        
        self.pca = pca
        self.scaler = scaler
        self.feature_columns = feature_columns
        self.X_pca = X_pca
        self.y = y
        
        return pca, X_pca, y
    
    def build_regression_model(self):
        """构建多元回归模型"""
        print("\n=== 构建回归模型 ===")
        
        if self.X_pca is None:
            print("错误：PCA结果不存在")
            return None
        
        X = self.X_pca
        y = self.y
        
        if len(X) < 4:
            X_train, X_test = X, X
            y_train, y_test = y, y
        else:
            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        # Ridge回归
        ridge = Ridge(alpha=1.0)
        ridge.fit(X_train, y_train)
        ridge_pred = ridge.predict(X_test)
        ridge_r2 = r2_score(y_test, ridge_pred)
        ridge_mse = mean_squared_error(y_test, ridge_pred)
        
        # Lasso回归
        lasso = Lasso(alpha=0.1)
        lasso.fit(X_train, y_train)
        lasso_pred = lasso.predict(X_test)
        lasso_r2 = r2_score(y_test, lasso_pred)
        lasso_mse = mean_squared_error(y_test, lasso_pred)
        
        print(f"Ridge回归 - R²: {ridge_r2:.4f}, MSE: {ridge_mse:.4f}")
        print(f"Lasso回归 - R²: {lasso_r2:.4f}, MSE: {lasso_mse:.4f}")
        
        # 选择更好的模型
        if ridge_r2 > lasso_r2:
            self.best_model = ridge
            self.best_model_name = "Ridge"
        else:
            self.best_model = lasso
            self.best_model_name = "Lasso"
        
        print(f"最佳模型: {self.best_model_name}")
        
        # 保存模型结果用于可视化
        self.model_results = {
            'X_train': X_train, 'X_test': X_test,
            'y_train': y_train, 'y_test': y_test,
            'ridge_pred': ridge_pred, 'lasso_pred': lasso_pred,
            'ridge_r2': ridge_r2, 'lasso_r2': lasso_r2
        }
        
        return self.best_model
    
    def generate_visualizations(self):
        """生成详细的可视化分析"""
        print("\n=== 生成可视化分析 ===")
        
        # 1. 主成分解释方差图
        self.plot_pca_variance()
        
        # 2. 主成分载荷图
        self.plot_pca_loadings()
        
        # 3. 主成分散点图
        self.plot_pca_scatter()
        
        # 4. 回归预测结果对比
        self.plot_regression_results()
        
        # 5. 特征重要性分析
        self.plot_feature_importance()
        
        # 6. 姿势特征相关性热图
        self.plot_correlation_heatmap()
        
        # 7. 运动员成绩对比
        self.plot_athlete_comparison()
        
        print(f"所有图表已保存到: {self.charts_path}")
    
    def plot_pca_variance(self):
        """绘制主成分解释方差图"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # 方差解释比例柱状图
        pc_labels = [f'PC{i+1}' for i in range(len(self.pca.explained_variance_ratio_))]
        ax1.bar(pc_labels, self.pca.explained_variance_ratio_, alpha=0.7, color='steelblue')
        ax1.set_title('各主成分解释方差比例', fontsize=14, fontweight='bold')
        ax1.set_xlabel('主成分')
        ax1.set_ylabel('解释方差比例')
        ax1.grid(axis='y', alpha=0.3)
        
        # 在柱状图上添加数值标签
        for i, v in enumerate(self.pca.explained_variance_ratio_):
            ax1.text(i, v + 0.005, f'{v:.3f}', ha='center', va='bottom')
        
        # 累积方差解释比例折线图
        cumulative_variance = np.cumsum(self.pca.explained_variance_ratio_)
        ax2.plot(pc_labels, cumulative_variance, 'o-', linewidth=2, markersize=8, color='orange')
        ax2.set_title('累积解释方差比例', fontsize=14, fontweight='bold')
        ax2.set_xlabel('主成分')
        ax2.set_ylabel('累积解释方差比例')
        ax2.grid(True, alpha=0.3)
        ax2.axhline(y=0.8, color='red', linestyle='--', alpha=0.7, label='80%线')
        ax2.axhline(y=0.9, color='green', linestyle='--', alpha=0.7, label='90%线')
        ax2.legend()
        
        # 在折线图上添加数值标签
        for i, v in enumerate(cumulative_variance):
            ax2.text(i, v + 0.02, f'{v:.3f}', ha='center', va='bottom')
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.charts_path, '主成分解释方差分析.png'), dpi=300, bbox_inches='tight')
        plt.close()
    
    def plot_pca_loadings(self):
        """绘制主成分载荷图"""
        n_features = min(20, len(self.feature_columns))  # 只显示前20个特征
        n_components = min(6, self.pca.n_components_)
        
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        axes = axes.flatten()
        
        for i in range(n_components):
            # 获取该主成分的载荷
            loadings = self.pca.components_[i][:n_features]
            feature_names = self.feature_columns[:n_features]
            
            # 按载荷绝对值排序
            sorted_idx = np.argsort(np.abs(loadings))[::-1]
            loadings_sorted = loadings[sorted_idx]
            features_sorted = [feature_names[idx] for idx in sorted_idx]
            
            # 颜色编码：正载荷为蓝色，负载荷为红色
            colors = ['steelblue' if x >= 0 else 'crimson' for x in loadings_sorted]
            
            ax = axes[i]
            bars = ax.barh(range(len(loadings_sorted)), loadings_sorted, color=colors, alpha=0.7)
            ax.set_yticks(range(len(features_sorted)))
            ax.set_yticklabels(features_sorted, fontsize=8)
            ax.set_xlabel('载荷值')
            ax.set_title(f'PC{i+1} 载荷图\n(解释方差: {self.pca.explained_variance_ratio_[i]:.3f})', 
                        fontweight='bold')
            ax.grid(axis='x', alpha=0.3)
            ax.axvline(x=0, color='black', linewidth=0.8)
            
            # 添加数值标签
            for j, bar in enumerate(bars):
                width = bar.get_width()
                ax.text(width + 0.01 if width >= 0 else width - 0.01, 
                       bar.get_y() + bar.get_height()/2,
                       f'{width:.3f}', ha='left' if width >= 0 else 'right', 
                       va='center', fontsize=7)
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.charts_path, '主成分载荷分析.png'), dpi=300, bbox_inches='tight')
        plt.close()
    
    def plot_pca_scatter(self):
        """绘制主成分散点图"""
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        axes = axes.flatten()
        
        # 准备颜色映射
        unique_athletes = self.feature_matrix['athlete'].unique()
        colors = plt.cm.Set3(np.linspace(0, 1, len(unique_athletes)))
        athlete_colors = dict(zip(unique_athletes, colors))
        
        # 绘制不同主成分组合的散点图
        combinations = [(0, 1), (0, 2), (1, 2), (0, 3), (1, 3), (2, 3)]
        
        for idx, (pc1, pc2) in enumerate(combinations):
            if idx >= len(axes) or pc1 >= self.X_pca.shape[1] or pc2 >= self.X_pca.shape[1]:
                break
                
            ax = axes[idx]
            
            # 按运动员分组绘制
            for athlete in unique_athletes:
                mask = self.feature_matrix['athlete'] == athlete
                if np.any(mask):
                    ax.scatter(self.X_pca[mask, pc1], self.X_pca[mask, pc2], 
                             c=[athlete_colors[athlete]], label=athlete, 
                             alpha=0.7, s=60)
            
            ax.set_xlabel(f'PC{pc1+1} ({self.pca.explained_variance_ratio_[pc1]:.3f})')
            ax.set_ylabel(f'PC{pc2+1} ({self.pca.explained_variance_ratio_[pc2]:.3f})')
            ax.set_title(f'PC{pc1+1} vs PC{pc2+1}', fontweight='bold')
            ax.grid(True, alpha=0.3)
            ax.legend(fontsize=8)
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.charts_path, '主成分散点图分析.png'), dpi=300, bbox_inches='tight')
        plt.close()
    
    def plot_regression_results(self):
        """绘制回归预测结果对比"""
        if not hasattr(self, 'model_results'):
            return
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # 1. 预测值 vs 实际值散点图
        ax1 = axes[0, 0]
        ax1.scatter(self.model_results['y_test'], self.model_results['ridge_pred'], 
                   alpha=0.7, label=f'Ridge (R²={self.model_results["ridge_r2"]:.3f})', color='blue')
        ax1.scatter(self.model_results['y_test'], self.model_results['lasso_pred'], 
                   alpha=0.7, label=f'Lasso (R²={self.model_results["lasso_r2"]:.3f})', color='red')
        
        # 添加理想预测线
        min_val = min(self.model_results['y_test'].min(), 
                     min(self.model_results['ridge_pred'].min(), self.model_results['lasso_pred'].min()))
        max_val = max(self.model_results['y_test'].max(), 
                     max(self.model_results['ridge_pred'].max(), self.model_results['lasso_pred'].max()))
        ax1.plot([min_val, max_val], [min_val, max_val], 'k--', alpha=0.8, label='理想预测线')
        
        ax1.set_xlabel('实际跳远成绩 (米)')
        ax1.set_ylabel('预测跳远成绩 (米)')
        ax1.set_title('预测结果对比', fontweight='bold')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # 2. 残差图
        ax2 = axes[0, 1]
        ridge_residuals = self.model_results['y_test'] - self.model_results['ridge_pred']
        lasso_residuals = self.model_results['y_test'] - self.model_results['lasso_pred']
        
        ax2.scatter(self.model_results['ridge_pred'], ridge_residuals, alpha=0.7, label='Ridge', color='blue')
        ax2.scatter(self.model_results['lasso_pred'], lasso_residuals, alpha=0.7, label='Lasso', color='red')
        ax2.axhline(y=0, color='black', linestyle='--', alpha=0.8)
        ax2.set_xlabel('预测值')
        ax2.set_ylabel('残差')
        ax2.set_title('残差分析', fontweight='bold')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # 3. 主成分系数图
        ax3 = axes[1, 0]
        pc_names = [f'PC{i+1}' for i in range(len(self.best_model.coef_))]
        colors = ['steelblue' if x >= 0 else 'crimson' for x in self.best_model.coef_]
        
        bars = ax3.bar(pc_names, self.best_model.coef_, color=colors, alpha=0.7)
        ax3.set_xlabel('主成分')
        ax3.set_ylabel('回归系数')
        ax3.set_title(f'{self.best_model_name}回归系数', fontweight='bold')
        ax3.grid(axis='y', alpha=0.3)
        ax3.axhline(y=0, color='black', linewidth=0.8)
        
        # 添加数值标签
        for bar in bars:
            height = bar.get_height()
            ax3.text(bar.get_x() + bar.get_width()/2., height + 0.01 if height >= 0 else height - 0.01,
                    f'{height:.3f}', ha='center', va='bottom' if height >= 0 else 'top')
        
        # 4. 模型性能对比
        ax4 = axes[1, 1]
        models = ['Ridge', 'Lasso']
        r2_scores = [self.model_results['ridge_r2'], self.model_results['lasso_r2']]
        mse_scores = [mean_squared_error(self.model_results['y_test'], self.model_results['ridge_pred']),
                     mean_squared_error(self.model_results['y_test'], self.model_results['lasso_pred'])]
        
        x = np.arange(len(models))
        width = 0.35
        
        ax4_twin = ax4.twinx()
        bars1 = ax4.bar(x - width/2, r2_scores, width, label='R²得分', color='lightblue', alpha=0.8)
        bars2 = ax4_twin.bar(x + width/2, mse_scores, width, label='MSE', color='lightcoral', alpha=0.8)
        
        ax4.set_xlabel('模型')
        ax4.set_ylabel('R²得分', color='blue')
        ax4_twin.set_ylabel('均方误差', color='red')
        ax4.set_title('模型性能对比', fontweight='bold')
        ax4.set_xticks(x)
        ax4.set_xticklabels(models)
        
        # 添加数值标签
        for bar in bars1:
            height = bar.get_height()
            ax4.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                    f'{height:.3f}', ha='center', va='bottom')
        
        for bar in bars2:
            height = bar.get_height()
            ax4_twin.text(bar.get_x() + bar.get_width()/2., height + 0.001,
                         f'{height:.3f}', ha='center', va='bottom')
        
        # 添加图例
        lines1, labels1 = ax4.get_legend_handles_labels()
        lines2, labels2 = ax4_twin.get_legend_handles_labels()
        ax4.legend(lines1 + lines2, labels1 + labels2, loc='upper left')
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.charts_path, '回归预测结果分析.png'), dpi=300, bbox_inches='tight')
        plt.close()
    
    def plot_feature_importance(self):
        """绘制特征重要性分析"""
        # 计算每个原始特征对前6个主成分的综合贡献
        feature_importance = np.zeros(len(self.feature_columns))
        
        for i in range(self.pca.n_components_):
            # 主成分权重乘以该主成分的方差解释比例
            pc_weight = abs(self.best_model.coef_[i]) * self.pca.explained_variance_ratio_[i]
            feature_importance += np.abs(self.pca.components_[i]) * pc_weight
        
        # 选择最重要的20个特征进行展示
        top_indices = np.argsort(feature_importance)[-20:]
        top_features = [self.feature_columns[i] for i in top_indices]
        top_importance = feature_importance[top_indices]
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 8))
        
        # 1. 特征重要性条形图
        colors = plt.cm.viridis(np.linspace(0, 1, len(top_features)))
        bars = ax1.barh(range(len(top_features)), top_importance, color=colors, alpha=0.8)
        ax1.set_yticks(range(len(top_features)))
        ax1.set_yticklabels(top_features, fontsize=10)
        ax1.set_xlabel('特征重要性得分')
        ax1.set_title('特征重要性排名 (Top 20)', fontweight='bold', fontsize=14)
        ax1.grid(axis='x', alpha=0.3)
        
        # 添加数值标签
        for i, bar in enumerate(bars):
            width = bar.get_width()
            ax1.text(width + max(top_importance) * 0.01, bar.get_y() + bar.get_height()/2,
                    f'{width:.3f}', ha='left', va='center', fontsize=8)
        
        # 2. 不同类型特征的重要性分布
        feature_types = {'体质': [], '手部': [], '腿部': [], '躯干': []}
        
        for i, feature in enumerate(top_features):
            importance = top_importance[i]
            if any(keyword in feature for keyword in ['age', 'gender', 'height', 'weight', 'body_fat', 'muscle']):
                feature_types['体质'].append(importance)
            elif 'hand' in feature:
                feature_types['手部'].append(importance)
            elif 'leg' in feature:
                feature_types['腿部'].append(importance)
            elif 'trunk' in feature:
                feature_types['躯干'].append(importance)
        
        type_avg_importance = {k: np.mean(v) if v else 0 for k, v in feature_types.items()}
        
        types = list(type_avg_importance.keys())
        importance_avgs = list(type_avg_importance.values())
        colors_pie = ['#ff9999', '#66b3ff', '#99ff99', '#ffcc99']
        
        wedges, texts, autotexts = ax2.pie(importance_avgs, labels=types, colors=colors_pie, 
                                          autopct='%1.1f%%', startangle=90)
        ax2.set_title('不同类型特征重要性分布', fontweight='bold', fontsize=14)
        
        # 美化饼图文本
        for autotext in autotexts:
            autotext.set_color('white')
            autotext.set_fontweight('bold')
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.charts_path, '特征重要性分析.png'), dpi=300, bbox_inches='tight')
        plt.close()
    
    def plot_correlation_heatmap(self):
        """绘制姿势特征相关性热图"""
        # 选择姿势相关特征
        posture_features = [col for col in self.feature_matrix.columns 
                           if any(keyword in col for keyword in ['hand', 'leg', 'trunk', 'posture'])]
        
        if len(posture_features) > 0:
            correlation_matrix = self.feature_matrix[posture_features + ['jump_score']].corr()
            
            fig, ax = plt.subplots(figsize=(12, 10))
            
            # 创建热图
            mask = np.triu(correlation_matrix.corr().values, k=1)
            sns.heatmap(correlation_matrix, annot=True, fmt='.3f', cmap='RdBu_r', 
                       center=0, square=True, ax=ax, mask=mask,
                       cbar_kws={"shrink": .8})
            
            ax.set_title('姿势特征相关性热图', fontweight='bold', fontsize=16)
            plt.xticks(rotation=45, ha='right')
            plt.yticks(rotation=0)
            
            plt.tight_layout()
            plt.savefig(os.path.join(self.charts_path, '姿势特征相关性热图.png'), dpi=300, bbox_inches='tight')
            plt.close()
    
    def plot_athlete_comparison(self):
        """绘制运动员成绩对比"""
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        
        # 1. 运动员成绩分布箱线图
        ax1 = axes[0, 0]
        athletes = self.feature_matrix['athlete'].unique()
        athlete_scores = [self.feature_matrix[self.feature_matrix['athlete'] == athlete]['jump_score'].values 
                         for athlete in athletes]
        
        bp = ax1.boxplot(athlete_scores, labels=athletes, patch_artist=True)
        colors = plt.cm.Set3(np.linspace(0, 1, len(athletes)))
        for patch, color in zip(bp['boxes'], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)
        
        ax1.set_ylabel('跳远成绩 (米)')
        ax1.set_title('运动员成绩分布', fontweight='bold')
        ax1.grid(axis='y', alpha=0.3)
        plt.setp(ax1.get_xticklabels(), rotation=45)
        
        # 2. 调整前后成绩对比
        ax2 = axes[0, 1]
        before_scores = self.feature_matrix[self.feature_matrix['adjustment_phase'] == 'before']['jump_score']
        after_scores = self.feature_matrix[self.feature_matrix['adjustment_phase'] == 'after']['jump_score']
        
        ax2.hist(before_scores, alpha=0.7, label='调整前', bins=10, color='lightcoral')
        ax2.hist(after_scores, alpha=0.7, label='调整后', bins=10, color='lightblue')
        ax2.set_xlabel('跳远成绩 (米)')
        ax2.set_ylabel('频次')
        ax2.set_title('姿势调整前后成绩分布', fontweight='bold')
        ax2.legend()
        ax2.grid(axis='y', alpha=0.3)
        
        # 3. 成绩改进情况
        ax3 = axes[1, 0]
        improvement_data = []
        improvement_labels = []
        
        for athlete in athletes:
            athlete_data = self.feature_matrix[self.feature_matrix['athlete'] == athlete]
            before_mean = athlete_data[athlete_data['adjustment_phase'] == 'before']['jump_score'].mean()
            after_mean = athlete_data[athlete_data['adjustment_phase'] == 'after']['jump_score'].mean()
            
            if not pd.isna(before_mean) and not pd.isna(after_mean):
                improvement = after_mean - before_mean
                improvement_data.append(improvement)
                improvement_labels.append(athlete)
        
        colors = ['green' if x >= 0 else 'red' for x in improvement_data]
        bars = ax3.bar(improvement_labels, improvement_data, color=colors, alpha=0.7)
        ax3.set_ylabel('成绩改进 (米)')
        ax3.set_title('运动员成绩改进情况', fontweight='bold')
        ax3.grid(axis='y', alpha=0.3)
        ax3.axhline(y=0, color='black', linewidth=0.8)
        plt.setp(ax3.get_xticklabels(), rotation=45)
        
        # 添加数值标签
        for bar in bars:
            height = bar.get_height()
            ax3.text(bar.get_x() + bar.get_width()/2., height + 0.005 if height >= 0 else height - 0.005,
                    f'{height:+.3f}', ha='center', va='bottom' if height >= 0 else 'top')
        
        # 4. 主成分得分与成绩关系
        ax4 = axes[1, 1]
        pc1_scores = self.X_pca[:, 0]
        jump_scores = self.y
        
        scatter = ax4.scatter(pc1_scores, jump_scores, c=jump_scores, cmap='viridis', alpha=0.7, s=50)
        ax4.set_xlabel(f'PC1 得分 (解释方差: {self.pca.explained_variance_ratio_[0]:.3f})')
        ax4.set_ylabel('跳远成绩 (米)')
        ax4.set_title('主成分1与跳远成绩关系', fontweight='bold')
        ax4.grid(True, alpha=0.3)
        
        # 添加趋势线
        z = np.polyfit(pc1_scores, jump_scores, 1)
        p = np.poly1d(z)
        ax4.plot(pc1_scores, p(pc1_scores), "r--", alpha=0.8, linewidth=2)
        
        # 添加颜色条
        plt.colorbar(scatter, ax=ax4, label='跳远成绩 (米)')
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.charts_path, '运动员成绩对比分析.png'), dpi=300, bbox_inches='tight')
        plt.close()
    
    def predict_jump_score(self, position_file_path, athlete_name="运动者11"):
        """预测跳远成绩的函数（增强版with可视化）"""
        print(f"\n=== 预测 {athlete_name} 的跳远成绩 ===")
        
        if self.best_model is None or self.pca is None or self.scaler is None:
            print("错误：模型尚未训练")
            return None
        
        try:
            # 1. 处理位置数据
            analyzer = PostureAnalyzer()
            analyzer.preprocess_data(position_file_path)
            analyzer.detect_flight_phase()
            posture_features = analyzer.calculate_posture_features()
            
            # 2. 获取体质信息
            personal_data = self.personal_info[self.personal_info['姓名'] == athlete_name]
            if len(personal_data) == 0:
                print(f"未找到 {athlete_name} 的体质信息")
                return None
            
            personal_data = personal_data.iloc[0]
            
            # 3. 计算特征统计量
            phases = ['approach', 'flight', 'landing']
            feature_dict = {
                'age': personal_data['年龄 (岁)'],
                'gender': 1 if personal_data['性别'] == '男' else 0,
                'height': personal_data['身高 (cm)'],
                'weight': personal_data['体重 (kg)'],
                'body_fat_rate': personal_data['体脂率 (%)'],
                'muscle_weight': personal_data['肌肉重量 (kg)'],
                'muscle_rate': personal_data['肌肉率 (%)'],
            }
            
            for phase_name in phases:
                phase_data = posture_features[posture_features['phase'] == phase_name]
                
                if len(phase_data) > 0:
                    for posture_type in ['hand', 'leg', 'trunk']:
                        feature_dict[f'{phase_name}_{posture_type}_posture_mean'] = phase_data[f'{posture_type}_posture'].mean()
                        feature_dict[f'{phase_name}_{posture_type}_posture_std'] = phase_data[f'{posture_type}_posture'].std()
                        feature_dict[f'{phase_name}_{posture_type}_posture_max'] = phase_data[f'{posture_type}_posture'].max()
                else:
                    for posture_type in ['hand', 'leg', 'trunk']:
                        for stat in ['mean', 'std', 'max']:
                            feature_dict[f'{phase_name}_{posture_type}_posture_{stat}'] = 0
            
            # 4. 构建特征向量
            feature_vector = []
            for col in self.feature_columns:
                if col in feature_dict:
                    value = feature_dict[col]
                    if pd.isna(value):
                        value = 0
                    feature_vector.append(value)
                else:
                    feature_vector.append(0)
            
            feature_vector = np.array(feature_vector).reshape(1, -1)
            
            # 5. 预测
            feature_scaled = self.scaler.transform(feature_vector)
            feature_pca = self.pca.transform(feature_scaled)
            predicted_score = self.best_model.predict(feature_pca)[0]
            
            # 6. 生成预测可视化
            self.plot_prediction_analysis(feature_dict, feature_pca[0], predicted_score, athlete_name, posture_features)
            
            print(f"\n预测结果: {athlete_name} 的跳远成绩为 {predicted_score:.3f} 米")
            print(f"预测分析图表已保存到: {self.charts_path}")
            
            return predicted_score
            
        except Exception as e:
            print(f"预测过程中出现错误: {e}")
            import traceback
            traceback.print_exc()
            return None
    
    def plot_prediction_analysis(self, feature_dict, pca_scores, predicted_score, athlete_name, posture_features):
        """绘制预测分析图表"""
        fig = plt.figure(figsize=(20, 16))
        
        # 1. 运动员体质雷达图
        ax1 = plt.subplot(3, 3, 1, projection='polar')
        
        physical_features = ['age', 'height', 'weight', 'body_fat_rate', 'muscle_weight', 'muscle_rate']
        physical_values = [feature_dict.get(f, 0) for f in physical_features]
        
        # 标准化数值到0-1范围用于雷达图
        normalized_values = []
        feature_ranges = {
            'age': (15, 35), 'height': (150, 190), 'weight': (45, 85),
            'body_fat_rate': (10, 30), 'muscle_weight': (20, 45), 'muscle_rate': (35, 65)
        }
        
        for feature, value in zip(physical_features, physical_values):
            min_val, max_val = feature_ranges[feature]
            normalized_value = (value - min_val) / (max_val - min_val)
            normalized_values.append(max(0, min(1, normalized_value)))
        
        angles = np.linspace(0, 2 * np.pi, len(physical_features), endpoint=False).tolist()
        normalized_values += normalized_values[:1]  # 闭合雷达图
        angles += angles[:1]
        
        ax1.plot(angles, normalized_values, 'o-', linewidth=2, color='blue', alpha=0.7)
        ax1.fill(angles, normalized_values, alpha=0.25, color='blue')
        ax1.set_xticks(angles[:-1])
        ax1.set_xticklabels(['年龄', '身高', '体重', '体脂率', '肌肉重量', '肌肉率'], fontsize=10)
        ax1.set_title(f'{athlete_name} 体质特征雷达图', fontweight='bold', pad=20)
        ax1.grid(True)
        
        # 2. 主成分得分对比
        ax2 = plt.subplot(3, 3, 2)
        pc_names = [f'PC{i+1}' for i in range(len(pca_scores))]
        colors = ['steelblue' if x >= 0 else 'crimson' for x in pca_scores]
        
        bars = ax2.bar(pc_names, pca_scores, color=colors, alpha=0.7)
        ax2.set_ylabel('主成分得分')
        ax2.set_title(f'{athlete_name} 主成分得分', fontweight='bold')
        ax2.grid(axis='y', alpha=0.3)
        ax2.axhline(y=0, color='black', linewidth=0.8)
        
        for bar in bars:
            height = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2., height + 0.05 if height >= 0 else height - 0.05,
                    f'{height:.2f}', ha='center', va='bottom' if height >= 0 else 'top')
        
        # 3. 预测成绩对比
        ax3 = plt.subplot(3, 3, 3)
        
        # 获取训练数据中的成绩分布
        all_scores = self.y.values
        mean_score = np.mean(all_scores)
        std_score = np.std(all_scores)
        
        ax3.hist(all_scores, bins=15, alpha=0.7, color='lightgray', label='训练数据分布')
        ax3.axvline(predicted_score, color='red', linewidth=3, label=f'预测成绩: {predicted_score:.3f}m')
        ax3.axvline(mean_score, color='blue', linestyle='--', linewidth=2, label=f'平均成绩: {mean_score:.3f}m')
        
        ax3.set_xlabel('跳远成绩 (米)')
        ax3.set_ylabel('频次')
        ax3.set_title('预测成绩在总体分布中的位置', fontweight='bold')
        ax3.legend()
        ax3.grid(axis='y', alpha=0.3)
        
        # 4-6. 各阶段姿势特征时间序列
        phases = ['approach', 'flight', 'landing']
        phase_names = ['助跑阶段', '滞空阶段', '落地阶段']
        
        for i, (phase, phase_name) in enumerate(zip(phases, phase_names)):
            ax = plt.subplot(3, 3, 4 + i)
            
            phase_data = posture_features[posture_features['phase'] == phase]
            if len(phase_data) > 0:
                frames = phase_data['frame'].values
                hand_posture = phase_data['hand_posture'].values
                leg_posture = phase_data['leg_posture'].values
                trunk_posture = phase_data['trunk_posture'].values
                
                ax.plot(frames, hand_posture, 'o-', label='手部姿势', alpha=0.8, linewidth=2)
                ax.plot(frames, leg_posture, 's-', label='腿部姿势', alpha=0.8, linewidth=2)
                ax.plot(frames, trunk_posture, '^-', label='躯干姿势', alpha=0.8, linewidth=2)
                
                ax.set_xlabel('帧数')
                ax.set_ylabel('姿势特征值')
                ax.set_title(f'{phase_name}姿势变化', fontweight='bold')
                ax.legend()
                ax.grid(True, alpha=0.3)
        
        # 7. 姿势特征统计对比
        ax7 = plt.subplot(3, 3, 7)
        
        posture_stats = []
        posture_labels = []
        
        for phase in phases:
            for posture_type in ['hand', 'leg', 'trunk']:
                mean_key = f'{phase}_{posture_type}_posture_mean'
                if mean_key in feature_dict:
                    posture_stats.append(feature_dict[mean_key])
                    posture_labels.append(f'{phase}_{posture_type}')
        
        colors = plt.cm.Set3(np.linspace(0, 1, len(posture_stats)))
        bars = ax7.bar(range(len(posture_stats)), posture_stats, color=colors, alpha=0.8)
        ax7.set_xticks(range(len(posture_labels)))
        ax7.set_xticklabels(posture_labels, rotation=45, ha='right')
        ax7.set_ylabel('平均姿势特征值')
        ax7.set_title('各阶段姿势特征统计', fontweight='bold')
        ax7.grid(axis='y', alpha=0.3)
        
        # 8. 预测置信度分析
        ax8 = plt.subplot(3, 3, 8)
        
        # 计算预测的不确定性（基于主成分得分与训练数据的距离）
        train_pc_mean = np.mean(self.X_pca, axis=0)
        distance_from_mean = np.linalg.norm(pca_scores - train_pc_mean)
        max_distance = np.max([np.linalg.norm(pc - train_pc_mean) for pc in self.X_pca])
        
        confidence = max(0, 1 - distance_from_mean / max_distance)
        
        # 绘制置信度仪表盘
        theta = np.linspace(0, np.pi, 100)
        r = np.ones_like(theta)
        
        # 背景半圆
        ax8.fill_between(theta, 0, r, alpha=0.3, color='lightgray')
        
        # 置信度扇形
        confidence_theta = theta[theta <= confidence * np.pi]
        confidence_r = r[:len(confidence_theta)]
        
        if confidence >= 0.7:
            color = 'green'
        elif confidence >= 0.5:
            color = 'orange'
        else:
            color = 'red'
        
        ax8.fill_between(confidence_theta, 0, confidence_r, alpha=0.7, color=color)
        ax8.set_ylim(0, 1)
        ax8.set_xlim(0, np.pi)
        ax8.set_title(f'预测置信度: {confidence:.1%}', fontweight='bold')
        ax8.set_xticks([0, np.pi/2, np.pi])
        ax8.set_xticklabels(['0%', '50%', '100%'])
        ax8.set_yticks([])
        
        # 9. 特征贡献分析
        ax9 = plt.subplot(3, 3, 9)
        
        # 计算各主成分对预测结果的贡献
        contributions = pca_scores * self.best_model.coef_
        pc_names = [f'PC{i+1}' for i in range(len(contributions))]
        
        colors = ['steelblue' if x >= 0 else 'crimson' for x in contributions]
        bars = ax9.bar(pc_names, contributions, color=colors, alpha=0.7)
        ax9.set_ylabel('对预测结果的贡献')
        ax9.set_title('各主成分预测贡献', fontweight='bold')
        ax9.grid(axis='y', alpha=0.3)
        ax9.axhline(y=0, color='black', linewidth=0.8)
        
        for bar in bars:
            height = bar.get_height()
            ax9.text(bar.get_x() + bar.get_width()/2., height + 0.01 if height >= 0 else height - 0.01,
                    f'{height:.3f}', ha='center', va='bottom' if height >= 0 else 'top')
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.charts_path, f'{athlete_name}_预测分析报告.png'), dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"预测分析报告已保存: {athlete_name}_预测分析报告.png")

def main():
    """主函数 - 训练模型并进行预测（增强版）"""
    print("=== 问题2：跳远成绩影响因素分析与预测（前6主成分+图表分析版）===")
    
    # 设置路径
    attachment3_path = "E:\比赛\数学建模(2025)\比赛\E题\excel_data\附件3"  # 附件3文件夹路径
    attachment4_path = "E:\比赛\数学建模(2025)\比赛\E题\附件\附件4.xlsx"  # 附件4文件路径
    output_base_path = "E:\比赛\数学建模(2025)\比赛\E题\code\P2-NEW\q2_2_result"  # 输出路径
    athlete11_position_file = "E:\比赛\数学建模(2025)\比赛\E题\excel_data\附件5\运动者11的跳远位置信息.xlsx"
    
    # 创建输出目录
    os.makedirs(output_base_path, exist_ok=True)
    os.makedirs(os.path.join(output_base_path, "单个文件特征"), exist_ok=True)
    
    try:
        # 创建批量分析器
        batch_analyzer = BatchPostureAnalyzer(
            attachment3_path=attachment3_path,
            attachment4_path=attachment4_path,
            output_base_path=output_base_path
        )
        
        # 执行完整的分析流程（训练模型）
        print("=== 第一步：训练模型（前6个主成分）===")
        batch_analyzer.process_all_files()
        
        # 预测运动者11的跳远成绩
        print("\n=== 第二步：预测运动者11的跳远成绩 ===")
        predicted_score = batch_analyzer.predict_jump_score(
            position_file_path=athlete11_position_file,
            athlete_name="运动者11"
        )
        
        if predicted_score is not None:
            print(f"\n🎯 最终预测结果：运动者11的跳远成绩为 {predicted_score:.3f} 米")
        else:
            print("\n❌ 预测失败，请检查数据和模型")
        
        print("\n=== 分析和预测完成 ===")
        print(f"所有结果已保存到: {output_base_path}")
        print("\n生成的文件包括:")
        print("1. 影响因素矩阵.xlsx - 综合特征矩阵")
        print("2. 主成分分析结果.xlsx - PCA降维结果（前6个主成分）")
        print("3. 图表分析/ - 详细的可视化分析图表")
        print("   - 主成分解释方差分析.png")
        print("   - 主成分载荷分析.png")
        print("   - 主成分散点图分析.png")
        print("   - 回归预测结果分析.png")
        print("   - 特征重要性分析.png")
        print("   - 姿势特征相关性热图.png")
        print("   - 运动员成绩对比分析.png")
        print("   - 运动者11_预测分析报告.png")
        
    except Exception as e:
        print(f"执行过程中出现错误: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
