import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import json
import yaml
import warnings
import re
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Union
from dataclasses import dataclass
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, f_regression, RFE
from sklearn.linear_model import ElasticNet, Lasso, Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import cross_val_score, LeaveOneOut, GridSearchCV
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
import xgboost as xgb
import shap
from scipy.stats import pearsonr
from scipy.signal import savgol_filter
import joblib
import matplotlib.patches as patches
from matplotlib import rcParams

warnings.filterwarnings('ignore')
rcParams['font.sans-serif'] = ['SimHei']
rcParams['axes.unicode_minus'] = False

@dataclass
class Config:
    """配置类"""
    # 数据路径配置
    data_paths: Dict[str, str] = None
    output_dir: str = "results"
    
    # 特征提取配置
    key_joints: List[int] = None
    biomech_features: List[str] = None
    time_window: int = 5
    
    # 模型配置
    model_params: Dict = None
    
    # 处理配置
    normalization_method: str = "standard"  # standard, robust, minmax
    pca_variance_ratio: float = 0.85
    feature_selection_k: int = 15
    
    def __post_init__(self):
        if self.key_joints is None:
            self.key_joints = [0, 12, 14, 16, 24, 26, 28, 29, 30]  # 关键关节点
        
        if self.biomech_features is None:
            self.biomech_features = [
                'ankle_angle', 'knee_angle', 'hip_angle', 'arm_angle',
                'takeoff_angle', 'forward_angle', 'extend_angle', 'landing_angle'
            ]
        
        if self.model_params is None:
            self.model_params = {
                'xgboost': {
                    'n_estimators': 100,
                    'max_depth': 3,
                    'learning_rate': 0.1,
                    'reg_alpha': 0.1,
                    'reg_lambda': 0.1,
                    'random_state': 42
                },
                'elastic_net': {
                    'alpha': 0.1,
                    'l1_ratio': 0.5,
                    'random_state': 42
                },
                'random_forest': {
                    'n_estimators': 100,
                    'max_depth': 5,
                    'random_state': 42
                }
            }

class DataLoader:
    """改进的数据加载器 - 支持复杂目录结构"""
    
    def __init__(self, config: Config):
        self.config = config
        
    def parse_filename(self, filename: str) -> Optional[Tuple[str, str]]:
        """
        解析文件名，提取运动者信息和测试次数
        
        Args:
            filename: 如 "运动者3第1次的跳远位置信息.xlsx"
            
        Returns:
            (athlete_name, test_number) 如 ("运动者3", "第1次")
        """
        # 正则表达式匹配模式
        pattern = r'(运动者\d+)(第\d+次)'
        match = re.search(pattern, filename)
        
        if match:
            athlete_name = match.group(1)
            test_number = match.group(2)
            return athlete_name, test_number
        
        return None
    
    def load_pose_data(self, file_path: str) -> pd.DataFrame:
        """加载单个姿态数据文件"""
        print(f"  加载姿态数据: {Path(file_path).name}")
        df = pd.read_excel(file_path)
        
        # 数据清洗（保持与问题1一致的处理方式）
        frame_col = df.columns[0]
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        data_cols = [col for col in numeric_cols if col != frame_col]
        
        # 填补缺失值
        for col in data_cols:
            df[col] = df[col].interpolate(method='linear')
            df[col] = df[col].fillna(method='ffill').fillna(method='bfill')
        
        df.reset_index(drop=True, inplace=True)
        df[frame_col] = range(len(df))
        
        return df
    
    def load_physique_data(self, file_path: str) -> pd.DataFrame:
        """加载体质数据"""
        print(f"加载体质数据: {file_path}")
        df = pd.read_excel(file_path)
        print(f"体质数据加载完成: {df.shape}")
        return df
    
    def parse_performance_text(self, content: str, is_after: bool = False) -> Dict[str, List[Tuple[str, float]]]:
        """
        解析成绩文本，返回详细的测试信息
        
        Args:
            content: 文本内容
            is_after: 是否为调整后成绩
            
        Returns:
            Dict[athlete_name, List[(test_number, score)]]
        """
        performance_data = {}
        lines = content.strip().split('\n')
        current_athlete = None
        
        for line in lines:
            line = line.strip()
            if not line:
                continue
            
            # 匹配运动者行
            if line.startswith('运动者'):
                if is_after and '调整后' in line:
                    current_athlete = line.replace('调整后', '').strip()
                elif not is_after and '调整后' not in line:
                    current_athlete = line.strip()
                else:
                    current_athlete = None
                
                if current_athlete:
                    performance_data[current_athlete] = []
            
            # 匹配测试成绩行
            elif '第' in line and '米' in line and current_athlete:
                # 解析 "第1次   1.33米" 这样的格式
                parts = line.split()
                if len(parts) >= 2:
                    test_number = parts[0]  # "第1次"
                    score_text = parts[1]   # "1.33米"
                    
                    try:
                        score = float(score_text.replace('米', ''))
                        performance_data[current_athlete].append((test_number, score))
                    except ValueError:
                        print(f"警告: 无法解析成绩 '{score_text}' 在行 '{line}'")
        
        return performance_data
    
    def load_performance_data(self, before_file: str, after_file: str) -> Dict:
        """加载并解析成绩数据"""
        print("加载并解析成绩数据...")
        
        # 读取文件
        with open(before_file, 'r', encoding='utf-8') as f:
            before_content = f.read()
        
        with open(after_file, 'r', encoding='utf-8') as f:
            after_content = f.read()
        
        # 解析成绩
        before_scores = self.parse_performance_text(before_content, is_after=False)
        after_scores = self.parse_performance_text(after_content, is_after=True)
        
        print(f"调整前成绩解析完成: {len(before_scores)} 个运动者")
        print(f"调整后成绩解析完成: {len(after_scores)} 个运动者")
        
        # 统计信息
        for athlete, tests in before_scores.items():
            print(f"  {athlete} 调整前: {len(tests)} 次测试")
        
        for athlete, tests in after_scores.items():
            print(f"  {athlete} 调整后: {len(tests)} 次测试")
        
        return {
            'before': before_scores,
            'after': after_scores
        }
    
    def find_pose_files(self, pose_data_dir: str) -> Dict[str, Dict[str, List[str]]]:
        """
        查找所有姿态数据文件并分类
        
        Returns:
            {
                'before': {
                    '运动者3': ['path1.xlsx', 'path2.xlsx'],
                    '运动者4': ['path1.xlsx']
                },
                'after': {
                    '运动者3': ['path1.xlsx', 'path2.xlsx'],
                    ...
                }
            }
        """
        print("扫描姿态数据文件...")
        
        pose_data_dir = Path(pose_data_dir)
        pose_files = {
            'before': {},
            'after': {}
        }
        
        # 扫描"姿势调整前"目录
        before_dir = pose_data_dir / "姿势调整前"
        if before_dir.exists():
            for file_path in before_dir.glob("*.xlsx"):
                parsed = self.parse_filename(file_path.name)
                if parsed:
                    athlete_name, test_number = parsed
                    if athlete_name not in pose_files['before']:
                        pose_files['before'][athlete_name] = []
                    pose_files['before'][athlete_name].append(str(file_path))
        
        # 扫描"姿势调整后"目录  
        after_dir = pose_data_dir / "姿势调整后"
        if after_dir.exists():
            for file_path in after_dir.glob("*.xlsx"):
                parsed = self.parse_filename(file_path.name)
                if parsed:
                    athlete_name, test_number = parsed
                    if athlete_name not in pose_files['after']:
                        pose_files['after'][athlete_name] = []
                    pose_files['after'][athlete_name].append(str(file_path))
        
        # 打印扫描结果
        print("姿态数据文件扫描结果:")
        for condition in ['before', 'after']:
            condition_name = "调整前" if condition == 'before' else "调整后"
            print(f"  {condition_name}:")
            for athlete, files in pose_files[condition].items():
                print(f"    {athlete}: {len(files)} 个文件")
        
        return pose_files
    
    def match_pose_and_score(self, pose_files: Dict, performance_data: Dict) -> List[Dict]:
        """
        匹配姿态数据和成绩数据，创建样本列表
        
        Returns:
            List of samples, each sample contains:
            {
                'athlete_name': str,
                'condition': 'before'/'after', 
                'test_number': str,
                'pose_file': str,
                'score': float,
                'sample_id': str
            }
        """
        print("匹配姿态数据和成绩数据...")
        
        samples = []
        
        for condition in ['before', 'after']:
            condition_name = "调整前" if condition == 'before' else "调整后"
            
            # 获取对应的成绩数据
            scores_data = performance_data[condition]
            files_data = pose_files[condition]
            
            print(f"\n处理{condition_name}数据:")
            
            for athlete_name in scores_data.keys():
                print(f"  处理{athlete_name}:")
                
                # 获取该运动者的成绩列表
                athlete_scores = dict(scores_data[athlete_name])  # {test_number: score}
                
                # 获取该运动者的文件列表
                athlete_files = files_data.get(athlete_name, [])
                
                # 为每个文件寻找对应的成绩
                for file_path in athlete_files:
                    # 从文件名解析测试次数
                    parsed = self.parse_filename(Path(file_path).name)
                    if parsed:
                        _, test_number = parsed
                        
                        # 查找对应成绩
                        if test_number in athlete_scores:
                            score = athlete_scores[test_number]
                            
                            sample = {
                                'athlete_name': athlete_name,
                                'condition': condition,
                                'test_number': test_number,
                                'pose_file': file_path,
                                'score': score,
                                'sample_id': f"{athlete_name}_{condition_name}_{test_number}"
                            }
                            
                            samples.append(sample)
                            print(f"    匹配成功: {test_number} -> {score}米")
                        else:
                            print(f"    警告: 找不到{test_number}对应的成绩")
                    else:
                        print(f"    警告: 无法解析文件名 {Path(file_path).name}")
        
        print(f"\n总共匹配到 {len(samples)} 个有效样本")
        return samples
    
    def load_all_data(self, pose_data_dir: str, physique_file: str, 
                     before_scores_file: str, after_scores_file: str) -> List[Dict]:
        """
        加载所有数据并返回样本列表
        
        Returns:
            List of complete samples with pose features, physique features, and scores
        """
        print("="*60)
        print("              开始加载所有数据")
        print("="*60)
        
        # 1. 加载体质数据
        physique_data = self.load_physique_data(physique_file)
        
        # 2. 加载成绩数据
        performance_data = self.load_performance_data(before_scores_file, after_scores_file)
        
        # 3. 扫描姿态数据文件
        pose_files = self.find_pose_files(pose_data_dir)
        
        # 4. 匹配姿态文件和成绩
        matched_samples = self.match_pose_and_score(pose_files, performance_data)
        
        # 5. 为每个样本加载数据和提取特征
        print("\n开始处理每个样本...")
        
        completed_samples = []
        
        for i, sample in enumerate(matched_samples, 1):
            print(f"\n处理样本 {i}/{len(matched_samples)}: {sample['sample_id']}")
            
            try:
                # 加载姿态数据
                pose_data = self.load_pose_data(sample['pose_file'])
                
                # 这里需要运动阶段分析 - 可以集成您的问题1代码
                # 为了简化演示，使用固定比例
                total_frames = len(pose_data)
                takeoff_frame = total_frames // 3
                landing_frame = total_frames * 2 // 3
                
                print(f"    姿态数据: {pose_data.shape}, 起跳帧: {takeoff_frame}, 落地帧: {landing_frame}")
                
                # 将处理好的数据添加到样本中
                sample['pose_data'] = pose_data
                sample['takeoff_frame'] = takeoff_frame
                sample['landing_frame'] = landing_frame
                sample['physique_data'] = physique_data
                
                completed_samples.append(sample)
                
            except Exception as e:
                print(f"    错误: 处理样本失败 - {e}")
                continue
        
        print(f"\n数据加载完成！成功处理 {len(completed_samples)} 个样本")
        
        # 打印样本分布统计
        self._print_sample_statistics(completed_samples)
        
        return completed_samples
    
    def _print_sample_statistics(self, samples: List[Dict]):
        """打印样本统计信息"""
        print("\n样本分布统计:")
        
        # 按运动者统计
        athlete_stats = {}
        for sample in samples:
            athlete = sample['athlete_name']
            condition = "调整前" if sample['condition'] == 'before' else "调整后"
            
            if athlete not in athlete_stats:
                athlete_stats[athlete] = {'调整前': 0, '调整后': 0}
            
            athlete_stats[athlete][condition] += 1
        
        for athlete, stats in sorted(athlete_stats.items()):
            print(f"  {athlete}: 调整前 {stats['调整前']} 个, 调整后 {stats['调整后']} 个")
        
        # 成绩分布
        scores = [sample['score'] for sample in samples]
        print(f"\n成绩分布:")
        print(f"  范围: {min(scores):.2f} - {max(scores):.2f} 米")
        print(f"  均值: {np.mean(scores):.2f} ± {np.std(scores):.2f} 米")
        print(f"  样本数: {len(scores)}")

class BiomechanicsFeatureExtractor:
    """生物力学特征提取器"""
    
    def __init__(self, config: Config):
        self.config = config
        
    def calculate_joint_angle(self, p1: np.ndarray, p2: np.ndarray, p3: np.ndarray) -> float:
        """计算三点构成的关节角度"""
        v1 = p1 - p2
        v2 = p3 - p2
        
        cos_angle = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))
        cos_angle = np.clip(cos_angle, -1.0, 1.0)
        angle = np.arccos(cos_angle)
        
        return np.degrees(angle)
    
    def extract_key_angles(self, pose_data: pd.DataFrame, frame_idx: int) -> Dict[str, float]:
        """提取关键角度特征"""
        angles = {}
        
        # 获取关键点坐标
        def get_point(idx):
            x_col = f"{idx}_X"
            y_col = f"{idx}_Y"
            return np.array([pose_data.iloc[frame_idx][x_col], pose_data.iloc[frame_idx][y_col]])
        
        try:
            # 踝关节角度 (24-26-28)
            angles['ankle_angle'] = self.calculate_joint_angle(
                get_point(24), get_point(26), get_point(28)
            )
            
            # 膝关节角度 (22-24-26，如果没有22用12代替)
            try:
                angles['knee_angle'] = self.calculate_joint_angle(
                    get_point(22), get_point(24), get_point(26)
                )
            except:
                angles['knee_angle'] = self.calculate_joint_angle(
                    get_point(12), get_point(24), get_point(26)
                )
            
            # 髋关节角度 (12-24-26)
            angles['hip_angle'] = self.calculate_joint_angle(
                get_point(12), get_point(24), get_point(26)
            )
            
            # 臂关节角度 (12-14-16)
            angles['arm_angle'] = self.calculate_joint_angle(
                get_point(12), get_point(14), get_point(16)
            )
            
            # 起跳角度（重心与地面夹角的近似）
            center_point = (get_point(12) + get_point(24)) / 2
            foot_point = get_point(30)
            ground_vector = np.array([1, 0])  # 水平方向
            body_vector = center_point - foot_point
            
            cos_takeoff = np.dot(body_vector, ground_vector) / np.linalg.norm(body_vector)
            angles['takeoff_angle'] = np.degrees(np.arccos(np.clip(abs(cos_takeoff), 0, 1)))
            
            # 前屈角度（躯干角度）
            head_point = get_point(0)
            hip_point = get_point(24)
            vertical_vector = np.array([0, -1])  # 垂直向上
            trunk_vector = head_point - hip_point
            
            cos_forward = np.dot(trunk_vector, vertical_vector) / np.linalg.norm(trunk_vector)
            angles['forward_angle'] = np.degrees(np.arccos(np.clip(abs(cos_forward), 0, 1)))
            
            # 前伸角度（大腿小腿夹角）
            angles['extend_angle'] = self.calculate_joint_angle(
                get_point(26), get_point(28), get_point(30)
            )
            
            # 落地角度（脚与地面夹角）
            foot_vector = get_point(30) - get_point(28)
            cos_landing = np.dot(foot_vector, ground_vector) / np.linalg.norm(foot_vector)
            angles['landing_angle'] = np.degrees(np.arccos(np.clip(abs(cos_landing), 0, 1)))
            
        except Exception as e:
            print(f"角度计算出错: {e}")
            # 如果计算失败，使用默认值
            for angle_name in self.config.biomech_features:
                if angle_name not in angles:
                    angles[angle_name] = 45.0  # 默认角度
        
        return angles
    
    def extract_gesture_features(self, pose_data: pd.DataFrame, takeoff_frame: int, landing_frame: int) -> Dict[str, float]:
        """提取姿势特征（基于用户原有公式）"""
        features = {}
        
        # 手部动作姿势
        hand_amplitude = 0
        hand_angle_change = 0
        
        # 腿部动作姿势
        leg_amplitude = 0
        leg_angle_change = 0
        
        # 腰部动作姿势
        trunk_amplitude = 0
        trunk_angle_change = 0
        
        for t in range(takeoff_frame, landing_frame + 1):
            try:
                # 手部动作 (14-12, 16-14)
                x14, y14 = pose_data.iloc[t]['14_X'], pose_data.iloc[t]['14_Y']
                x12, y12 = pose_data.iloc[t]['12_X'], pose_data.iloc[t]['12_Y']
                x16, y16 = pose_data.iloc[t]['16_X'], pose_data.iloc[t]['16_Y']
                
                hand_amplitude += np.sqrt((x14 - x12)**2 + (y14 - y12)**2)
                
                if t > takeoff_frame:
                    # 角度变化计算
                    prev_hand_angle = np.arctan2(y14 - y12, x14 - x12)
                    curr_hand_angle = np.arctan2(y16 - y14, x16 - x14)
                    hand_angle_change += abs(curr_hand_angle - prev_hand_angle)
                
                # 腿部动作 (24-26, 26-28)
                x24, y24 = pose_data.iloc[t]['24_X'], pose_data.iloc[t]['24_Y']
                x26, y26 = pose_data.iloc[t]['26_X'], pose_data.iloc[t]['26_Y']
                x28, y28 = pose_data.iloc[t]['28_X'], pose_data.iloc[t]['28_Y']
                
                leg_amplitude += np.sqrt((x24 - x26)**2 + (y24 - y26)**2)
                
                if t > takeoff_frame:
                    prev_leg_angle = np.arctan2(y24 - y26, x24 - x26)
                    curr_leg_angle = np.arctan2(y26 - y28, x26 - x28)
                    leg_angle_change += abs(curr_leg_angle - prev_leg_angle)
                
                # 腰部动作 (0-12, 12-24)
                x0, y0 = pose_data.iloc[t]['0_X'], pose_data.iloc[t]['0_Y']
                
                trunk_amplitude += np.sqrt((x0 - x12)**2 + (y0 - y12)**2)
                
                if t > takeoff_frame:
                    prev_trunk_angle = np.arctan2(y0 - y12, x0 - x12)
                    curr_trunk_angle = np.arctan2(y12 - y24, x12 - x24)
                    trunk_angle_change += abs(curr_trunk_angle - prev_trunk_angle)
                    
            except Exception:
                continue
        
        features['hand_gesture'] = hand_amplitude + hand_angle_change
        features['leg_gesture'] = leg_amplitude + leg_angle_change
        features['trunk_gesture'] = trunk_amplitude + trunk_angle_change
        
        return features
    
    def extract_kinematics_features(self, pose_data: pd.DataFrame, takeoff_frame: int, landing_frame: int) -> Dict[str, float]:
        """提取运动学特征"""
        features = {}
        
        # 计算重心轨迹
        center_of_gravity = []
        for t in range(takeoff_frame, landing_frame + 1):
            try:
                # 修复：正确计算所有关节点的重心
                x_coords = [pose_data.iloc[t][f'{i}_X'] for i in range(33) if f'{i}_X' in pose_data.columns]
                y_coords = [pose_data.iloc[t][f'{i}_Y'] for i in range(33) if f'{i}_Y' in pose_data.columns]
                
                if len(x_coords) == 0 or len(y_coords) == 0:
                    # 如果没有有效坐标，跳过此帧
                    continue
                    
                cog_x = np.mean(x_coords)
                cog_y = np.mean(y_coords)
                center_of_gravity.append([cog_x, cog_y])
                
            except Exception as e:
                print(f"警告: 第{t}帧重心计算失败: {e}")
                continue
        
        cog = np.array(center_of_gravity)
        
        if len(cog) > 1:
            # 速度特征
            velocity = np.diff(cog, axis=0)
            velocity_magnitude = np.linalg.norm(velocity, axis=1)
            
            features['max_velocity'] = np.max(velocity_magnitude)
            features['avg_velocity'] = np.mean(velocity_magnitude)
            features['velocity_x_max'] = np.max(np.abs(velocity[:, 0]))
            features['velocity_y_max'] = np.max(np.abs(velocity[:, 1]))
            
            # 加速度特征
            if len(velocity) > 1:
                acceleration = np.diff(velocity, axis=0)
                acceleration_magnitude = np.linalg.norm(acceleration, axis=1)
                
                features['max_acceleration'] = np.max(acceleration_magnitude)
                features['avg_acceleration'] = np.mean(acceleration_magnitude)
            else:
                features['max_acceleration'] = 0
                features['avg_acceleration'] = 0
            
            # 轨迹特征
            total_distance = np.sum(velocity_magnitude)
            horizontal_distance = abs(cog[-1, 0] - cog[0, 0])
            vertical_displacement = abs(cog[-1, 1] - cog[0, 1])
            
            features['total_distance'] = total_distance
            features['horizontal_distance'] = horizontal_distance
            features['vertical_displacement'] = vertical_displacement
            features['trajectory_efficiency'] = horizontal_distance / total_distance if total_distance > 0 else 0
            
        else:
            # 单帧情况的默认值
            for key in ['max_velocity', 'avg_velocity', 'velocity_x_max', 'velocity_y_max',
                       'max_acceleration', 'avg_acceleration', 'total_distance', 
                       'horizontal_distance', 'vertical_displacement', 'trajectory_efficiency']:
                features[key] = 0
        
        return features

class PhysiqueFeatureExtractor:
    """体质特征提取器"""
    
    def __init__(self, config: Config):
        self.config = config
    
    def extract_physique_features(self, physique_data: pd.DataFrame, athlete_name: str) -> Dict[str, float]:
        """提取体质特征"""
        features = {}
        
        # 查找运动者数据
        athlete_row = physique_data[physique_data['姓名'] == athlete_name]
        
        if athlete_row.empty:
            print(f"警告: 未找到运动者 {athlete_name} 的体质数据")
            return self._get_default_physique_features()
        
        row = athlete_row.iloc[0]
        
        # 基础特征
        features['age'] = row['年龄 (岁)']
        features['height'] = row['身高 (cm)']
        features['weight'] = row['体重 (kg)']
        features['body_fat_rate'] = row['体脂率 (%)']
        features['muscle_weight'] = row['肌肉重量 (kg)']
        features['bone_weight'] = row['骨量 (kg)']
        features['water_rate'] = row['水分率 (%)']
        features['metabolism'] = row['基础代谢 (kcal)']
        
        # 性别编码
        features['gender'] = 1 if row['性别'] == '男' else 0
        
        # 派生特征
        features['bmi'] = features['weight'] / (features['height'] / 100) ** 2
        features['muscle_rate'] = (features['muscle_weight'] / features['weight']) * 100
        features['explosive_index'] = (features['muscle_weight'] / features['weight']) * (features['metabolism'] / 1000)
        features['body_density'] = features['weight'] / (features['height'] / 100) ** 3
        features['muscle_bone_ratio'] = features['muscle_weight'] / features['bone_weight']
        
        return features
    
    def _get_default_physique_features(self) -> Dict[str, float]:
        """默认体质特征"""
        return {
            'age': 20, 'height': 170, 'weight': 60, 'body_fat_rate': 15,
            'muscle_weight': 30, 'bone_weight': 3, 'water_rate': 60,
            'metabolism': 1500, 'gender': 1, 'bmi': 20.8, 'muscle_rate': 50,
            'explosive_index': 30, 'body_density': 0.2, 'muscle_bone_ratio': 10
        }

class FeatureEngineering:
    """特征工程主类 - 适配新的数据结构"""
    
    def __init__(self, config: Config):
        self.config = config
        self.biomech_extractor = BiomechanicsFeatureExtractor(config)
        self.physique_extractor = PhysiqueFeatureExtractor(config)
    
    def extract_features_from_pose_data(self, pose_data: pd.DataFrame, takeoff_frame: int, landing_frame: int) -> Dict[str, float]:
        """从姿态数据提取特征"""
        features = {}
        
        # 在关键时刻提取角度特征
        key_frames = [takeoff_frame, (takeoff_frame + landing_frame) // 2, landing_frame]
        
        for i, frame in enumerate(key_frames):
            if frame < len(pose_data):
                angles = self.biomech_extractor.extract_key_angles(pose_data, frame)
                for angle_name, angle_val in angles.items():
                    features[f'{angle_name}_frame_{i}'] = angle_val
        
        # 提取整个运动过程的特征
        gesture_features = self.biomech_extractor.extract_gesture_features(pose_data, takeoff_frame, landing_frame)
        kinematics_features = self.biomech_extractor.extract_kinematics_features(pose_data, takeoff_frame, landing_frame)
        
        features.update(gesture_features)
        features.update(kinematics_features)
        
        return features
        
    def build_feature_matrix(self, samples: List[Dict]) -> Tuple[pd.DataFrame, pd.Series, List[str]]:
        """
        从样本列表构建特征矩阵
        
        Args:
            samples: 完整的样本列表
            
        Returns:
            X: 特征矩阵
            y: 目标向量
            sample_names: 样本名称列表
        """
        print("从样本列表构建特征矩阵...")
        
        feature_list = []
        target_list = []
        sample_names = []
        
        for sample in samples:
            print(f"  提取特征: {sample['sample_id']}")
            
            try:
                # 1. 提取姿态特征
                pose_features = self.extract_features_from_pose_data(
                    sample['pose_data'], 
                    sample['takeoff_frame'], 
                    sample['landing_frame']
                )
                
                # 2. 提取体质特征
                physique_features = self.physique_extractor.extract_physique_features(
                    sample['physique_data'], 
                    sample['athlete_name']
                )
                
                # 3. 合并特征
                combined_features = {**pose_features, **physique_features}
                
                # 4. 添加条件特征（调整前后）
                combined_features['is_after_adjustment'] = 1 if sample['condition'] == 'after' else 0
                
                feature_list.append(combined_features)
                target_list.append(sample['score'])
                sample_names.append(sample['sample_id'])
                
            except Exception as e:
                print(f"    错误: 特征提取失败 - {e}")
                continue
        
        # 转换为DataFrame
        X = pd.DataFrame(feature_list)
        y = pd.Series(target_list)
        
        print(f"特征矩阵构建完成: {X.shape}, 目标向量: {len(y)}")
        
        return X, y, sample_names

class FeatureSelector:
    """特征选择器"""
    
    def __init__(self, config: Config):
        self.config = config
        
    def select_features(self, X: pd.DataFrame, y: pd.Series) -> Tuple[pd.DataFrame, List[str], Dict]:
        """综合特征选择"""
        print("开始特征选择...")
        
        results = {}
        
        # 1. Lasso特征选择
        print("1. Lasso特征选择...")
        lasso = Lasso(alpha=0.01, random_state=42)
        lasso.fit(X, y)
        
        lasso_selected = X.columns[lasso.coef_ != 0].tolist()
        results['lasso_features'] = lasso_selected
        results['lasso_coefficients'] = dict(zip(X.columns, lasso.coef_))
        
        print(f"Lasso选择的特征数: {len(lasso_selected)}")
        
        # 2. 递归特征消除 (RFE)
        print("2. 递归特征消除...")
        rf_estimator = RandomForestRegressor(n_estimators=50, random_state=42)
        rfe = RFE(estimator=rf_estimator, n_features_to_select=self.config.feature_selection_k)
        rfe.fit(X, y)
        
        rfe_selected = X.columns[rfe.support_].tolist()
        results['rfe_features'] = rfe_selected
        results['rfe_ranking'] = dict(zip(X.columns, rfe.ranking_))
        
        print(f"RFE选择的特征数: {len(rfe_selected)}")
        
        # 3. 统计选择
        print("3. 统计特征选择...")
        selector = SelectKBest(score_func=f_regression, k=self.config.feature_selection_k)
        selector.fit(X, y)
        
        statistical_selected = X.columns[selector.get_support()].tolist()
        results['statistical_features'] = statistical_selected
        results['statistical_scores'] = dict(zip(X.columns, selector.scores_))
        
        print(f"统计方法选择的特征数: {len(statistical_selected)}")
        
        # 4. 综合选择 - 取交集和并集
        intersection_features = list(set(lasso_selected) & set(rfe_selected) & set(statistical_selected))
        union_features = list(set(lasso_selected) | set(rfe_selected) | set(statistical_selected))
        
        # 如果交集太少，使用出现频率高的特征
        if len(intersection_features) < 5:
            feature_counts = {}
            for feature in union_features:
                count = 0
                if feature in lasso_selected:
                    count += 1
                if feature in rfe_selected:
                    count += 1
                if feature in statistical_selected:
                    count += 1
                feature_counts[feature] = count
            
            # 选择出现次数最多的特征
            sorted_features = sorted(feature_counts.items(), key=lambda x: x[1], reverse=True)
            final_features = [f[0] for f in sorted_features[:self.config.feature_selection_k]]
        else:
            final_features = intersection_features
        
        results['final_features'] = final_features
        results['feature_importance_summary'] = self._calculate_importance_summary(X, y, final_features)
        
        print(f"最终选择的特征数: {len(final_features)}")
        print(f"最终特征: {final_features}")
        
        X_selected = X[final_features]
        
        return X_selected, final_features, results
    
    def _calculate_importance_summary(self, X: pd.DataFrame, y: pd.Series, features: List[str]) -> Dict:
        """计算特征重要性摘要"""
        importance_summary = {}
        
        X_subset = X[features]
        
        # 计算与目标的相关性
        correlations = {}
        for feature in features:
            corr, p_value = pearsonr(X_subset[feature], y)
            correlations[feature] = {'correlation': corr, 'p_value': p_value}
        
        importance_summary['correlations'] = correlations
        
        return importance_summary

class DimensionalityReducer:
    """降维器"""
    
    def __init__(self, config: Config):
        self.config = config
        
    def apply_pca(self, X: pd.DataFrame) -> Tuple[pd.DataFrame, Dict]:
        """应用主成分分析"""
        print("应用主成分分析降维...")
        
        # 标准化
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        # PCA
        pca = PCA()
        X_pca = pca.fit_transform(X_scaled)
        
        # 确定保留的成分数
        cumsum_ratio = np.cumsum(pca.explained_variance_ratio_)
        n_components = np.argmax(cumsum_ratio >= self.config.pca_variance_ratio) + 1
        
        # 重新应用PCA
        pca_final = PCA(n_components=n_components)
        X_pca_final = pca_final.fit_transform(X_scaled)
        
        # 创建结果DataFrame
        pca_columns = [f'PC{i+1}' for i in range(n_components)]
        X_pca_df = pd.DataFrame(X_pca_final, columns=pca_columns, index=X.index)
        
        pca_results = {
            'pca_model': pca_final,
            'scaler': scaler,
            'explained_variance_ratio': pca_final.explained_variance_ratio_,
            'cumulative_variance_ratio': np.cumsum(pca_final.explained_variance_ratio_),
            'n_components': n_components,
            'feature_loadings': pd.DataFrame(
                pca_final.components_.T,
                columns=pca_columns,
                index=X.columns
            )
        }
        
        print(f"PCA降维完成: {X.shape} -> {X_pca_df.shape}")
        print(f"保留方差比例: {pca_results['cumulative_variance_ratio'][-1]:.4f}")
        
        return X_pca_df, pca_results

class EnsembleModel:
    """集成模型"""
    
    def __init__(self, config: Config):
        self.config = config
        self.models = {}
        self.ensemble_weights = None
        
    def train_base_models(self, X: pd.DataFrame, y: pd.Series) -> Dict:
        """训练基础模型"""
        print("训练基础模型...")
        
        results = {}
        
        # 1. Elastic Net
        print("训练 Elastic Net...")
        elastic_net = ElasticNet(**self.config.model_params['elastic_net'])
        elastic_net.fit(X, y)
        self.models['elastic_net'] = elastic_net
        
        # 2. XGBoost
        print("训练 XGBoost...")
        xgb_model = xgb.XGBRegressor(**self.config.model_params['xgboost'])
        xgb_model.fit(X, y)
        self.models['xgboost'] = xgb_model
        
        # 3. Random Forest
        print("训练 Random Forest...")
        rf_model = RandomForestRegressor(**self.config.model_params['random_forest'])
        rf_model.fit(X, y)
        self.models['random_forest'] = rf_model
        
        # 交叉验证评估
        cv_results = {}
        loo = LeaveOneOut()
        
        for name, model in self.models.items():
            cv_scores = cross_val_score(model, X, y, cv=loo, scoring='r2')
            cv_results[name] = {
                'cv_r2_mean': cv_scores.mean(),
                'cv_r2_std': cv_scores.std(),
                'cv_scores': cv_scores
            }
            print(f"{name} CV R²: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
        
        results['cv_results'] = cv_results
        
        # 计算集成权重
        self._calculate_ensemble_weights(X, y)
        
        return results
    
    def _calculate_ensemble_weights(self, X: pd.DataFrame, y: pd.Series):
        """计算集成权重"""
        print("计算集成权重...")
        
        # 获取各模型的预测
        predictions = {}
        for name, model in self.models.items():
            predictions[name] = model.predict(X)
        
        # 最小化验证误差来确定权重
        from scipy.optimize import minimize
        
        def objective(weights):
            weights = weights / np.sum(weights)  # 归一化
            ensemble_pred = sum(w * pred for w, pred in zip(weights, predictions.values()))
            return mean_squared_error(y, ensemble_pred)
        
        # 初始权重均等
        initial_weights = np.ones(len(self.models)) / len(self.models)
        
        # 约束条件：权重和为1，权重非负
        constraints = {'type': 'eq', 'fun': lambda w: np.sum(w) - 1}
        bounds = [(0, 1) for _ in range(len(self.models))]
        
        result = minimize(objective, initial_weights, method='SLSQP', 
                         bounds=bounds, constraints=constraints)
        
        self.ensemble_weights = dict(zip(self.models.keys(), result.x))
        
        print(f"集成权重: {self.ensemble_weights}")
    
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """集成预测"""
        predictions = []
        
        for name, model in self.models.items():
            pred = model.predict(X)
            weight = self.ensemble_weights[name]
            predictions.append(weight * pred)
        
        return np.sum(predictions, axis=0)
    
    def get_feature_importance(self, feature_names: List[str]) -> pd.DataFrame:
        """获取特征重要性"""
        importance_df = pd.DataFrame(index=feature_names)
        
        # XGBoost特征重要性
        if 'xgboost' in self.models:
            importance_df['xgboost_importance'] = self.models['xgboost'].feature_importances_
        
        # Random Forest特征重要性
        if 'random_forest' in self.models:
            importance_df['rf_importance'] = self.models['random_forest'].feature_importances_
        
        # Elastic Net系数
        if 'elastic_net' in self.models:
            importance_df['elastic_net_coef'] = np.abs(self.models['elastic_net'].coef_)
        
        # 综合重要性（加权平均）
        if len(importance_df.columns) > 0:
            importance_df['ensemble_importance'] = importance_df.mean(axis=1)
            importance_df = importance_df.sort_values('ensemble_importance', ascending=False)
        
        return importance_df

class ModelEvaluator:
    """模型评估器"""
    
    def __init__(self, config: Config):
        self.config = config
        
    def comprehensive_evaluation(self, model: EnsembleModel, X: pd.DataFrame, y: pd.Series, 
                                sample_names: List[str]) -> Dict:
        """综合模型评估"""
        print("进行综合模型评估...")
        
        results = {}
        
        # 1. 基础指标
        y_pred = model.predict(X)
        
        results['metrics'] = {
            'r2_score': r2_score(y, y_pred),
            'rmse': np.sqrt(mean_squared_error(y, y_pred)),
            'mae': mean_absolute_error(y, y_pred),
            'mape': np.mean(np.abs((y - y_pred) / y)) * 100
        }
        
        print(f"R² Score: {results['metrics']['r2_score']:.4f}")
        print(f"RMSE: {results['metrics']['rmse']:.4f}")
        print(f"MAE: {results['metrics']['mae']:.4f}")
        print(f"MAPE: {results['metrics']['mape']:.2f}%")
        
        # 2. 残差分析
        residuals = y - y_pred
        results['residuals'] = {
            'residuals': residuals,
            'residuals_mean': residuals.mean(),
            'residuals_std': residuals.std(),
            'sample_names': sample_names,
            'y_true': y,
            'y_pred': y_pred
        }
        
        # 3. SHAP分析（如果模型支持）
        if hasattr(model.models.get('xgboost'), 'predict'):
            try:
                explainer = shap.TreeExplainer(model.models['xgboost'])
                shap_values = explainer.shap_values(X)
                
                results['shap_analysis'] = {
                    'shap_values': shap_values,
                    'feature_names': X.columns.tolist(),
                    'base_value': explainer.expected_value
                }
                print("SHAP分析完成")
            except Exception as e:
                print(f"SHAP分析失败: {e}")
                results['shap_analysis'] = None
        
        return results

class Visualizer:
    """可视化器"""
    
    def __init__(self, config: Config):
        self.config = config
        self.output_dir = Path(config.output_dir)
        self.output_dir.mkdir(exist_ok=True)
        
    def plot_feature_selection_results(self, selection_results: Dict, save: bool = True):
        """可视化特征选择结果"""
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle('特征选择结果分析', fontsize=16, fontweight='bold')
        
        # 1. Lasso系数
        ax1 = axes[0, 0]
        lasso_coefs = selection_results['lasso_coefficients']
        non_zero_coefs = {k: v for k, v in lasso_coefs.items() if v != 0}
        
        if non_zero_coefs:
            features = list(non_zero_coefs.keys())
            coefficients = list(non_zero_coefs.values())
            
            bars = ax1.barh(features, coefficients, alpha=0.7)
            ax1.set_xlabel('Lasso系数')
            ax1.set_title(f'Lasso特征选择 (选择了{len(features)}个特征)')
            ax1.grid(True, alpha=0.3)
            
            # 颜色编码
            colors = ['red' if c < 0 else 'blue' for c in coefficients]
            for bar, color in zip(bars, colors):
                bar.set_color(color)
        
        # 2. RFE排名
        ax2 = axes[0, 1]
        rfe_ranking = selection_results['rfe_ranking']
        selected_features = [k for k, v in rfe_ranking.items() if v == 1]
        
        # 只显示选中的特征
        if selected_features:
            ax2.barh(selected_features, [1] * len(selected_features), alpha=0.7, color='green')
            ax2.set_xlabel('选择状态')
            ax2.set_title(f'RFE特征选择 (选择了{len(selected_features)}个特征)')
            ax2.grid(True, alpha=0.3)
        
        # 3. 统计方法评分
        ax3 = axes[1, 0]
        stat_scores = selection_results['statistical_scores']
        final_features = selection_results['final_features']
        
        # 只显示最终选择的特征的得分
        final_scores = {k: v for k, v in stat_scores.items() if k in final_features}
        
        if final_scores:
            features = list(final_scores.keys())
            scores = list(final_scores.values())
            
            ax3.barh(features, scores, alpha=0.7, color='orange')
            ax3.set_xlabel('F统计量')
            ax3.set_title('统计方法特征评分')
            ax3.grid(True, alpha=0.3)
        
        # 4. 最终特征重要性对比
        ax4 = axes[1, 1]
        importance_summary = selection_results.get('feature_importance_summary', {})
        correlations = importance_summary.get('correlations', {})
        
        if correlations:
            features = list(correlations.keys())
            corr_values = [abs(correlations[f]['correlation']) for f in features]
            
            bars = ax4.barh(features, corr_values, alpha=0.7, color='purple')
            ax4.set_xlabel('与目标的相关性 (绝对值)')
            ax4.set_title('最终特征与跳远成绩的相关性')
            ax4.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save:
            plt.savefig(self.output_dir / '特征选择结果.png', dpi=300, bbox_inches='tight')
            print(f"特征选择结果图已保存")
        
        plt.show()
    
    def plot_pca_results(self, pca_results: Dict, save: bool = True):
        """可视化PCA结果"""
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle('主成分分析结果', fontsize=16, fontweight='bold')
        
        # 1. 解释方差比例
        ax1 = axes[0, 0]
        n_components = len(pca_results['explained_variance_ratio'])
        components = range(1, n_components + 1)
        
        ax1.bar(components, pca_results['explained_variance_ratio'], alpha=0.7, color='skyblue')
        ax1.set_xlabel('主成分')
        ax1.set_ylabel('解释方差比例')
        ax1.set_title('各主成分解释方差比例')
        ax1.grid(True, alpha=0.3)
        
        # 2. 累积解释方差
        ax2 = axes[0, 1]
        ax2.plot(components, pca_results['cumulative_variance_ratio'], 'o-', color='red', linewidth=2)
        ax2.axhline(y=0.85, color='gray', linestyle='--', alpha=0.7, label='85%阈值')
        ax2.set_xlabel('主成分数量')
        ax2.set_ylabel('累积解释方差比例')
        ax2.set_title('累积解释方差比例')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # 3. 特征载荷热力图 (前两个主成分)
        ax3 = axes[1, 0]
        loadings = pca_results['feature_loadings'].iloc[:, :2]  # 只取前两个主成分
        
        im = ax3.imshow(loadings.T, cmap='RdBu_r', aspect='auto')
        ax3.set_xticks(range(len(loadings.index)))
        ax3.set_xticklabels(loadings.index, rotation=45, ha='right')
        ax3.set_yticks(range(len(loadings.columns)))
        ax3.set_yticklabels(loadings.columns)
        ax3.set_title('前两个主成分的特征载荷')
        
        # 添加颜色条
        plt.colorbar(im, ax=ax3)
        
        # 4. 主成分贡献饼图
        ax4 = axes[1, 1]
        # 显示前5个主成分的贡献
        top_components = min(5, len(pca_results['explained_variance_ratio']))
        top_variance = pca_results['explained_variance_ratio'][:top_components]
        remaining = 1 - sum(top_variance)
        
        labels = [f'PC{i+1}' for i in range(top_components)]
        sizes = list(top_variance)
        
        if remaining > 0:
            labels.append('其他')
            sizes.append(remaining)
        
        ax4.pie(sizes, labels=labels, autopct='%1.1f%%', startangle=90)
        ax4.set_title('主成分方差贡献比例')
        
        plt.tight_layout()
        
        if save:
            plt.savefig(self.output_dir / 'PCA分析结果.png', dpi=300, bbox_inches='tight')
            print(f"PCA分析结果图已保存")
        
        plt.show()
    
    def plot_model_performance(self, evaluation_results: Dict, save: bool = True):
        """可视化模型性能"""
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle('模型性能评估结果', fontsize=16, fontweight='bold')
        
        residuals_data = evaluation_results['residuals']
        
        # 1. 预测值 vs 真实值
        ax1 = axes[0, 0]
        y_true = residuals_data['y_true']
        y_pred = residuals_data['y_pred']
        
        ax1.scatter(y_true, y_pred, alpha=0.7, color='blue')
        
        # 完美预测线
        min_val = min(min(y_true), min(y_pred))
        max_val = max(max(y_true), max(y_pred))
        ax1.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='完美预测')
        
        ax1.set_xlabel('真实值 (米)')
        ax1.set_ylabel('预测值 (米)')
        ax1.set_title('预测值 vs 真实值')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # 添加R²信息
        r2 = evaluation_results['metrics']['r2_score']
        ax1.text(0.05, 0.95, f'R² = {r2:.4f}', transform=ax1.transAxes, 
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
        
        # 2. 残差分布
        ax2 = axes[0, 1]
        residuals = residuals_data['residuals']
        
        ax2.hist(residuals, bins=10, alpha=0.7, color='green', edgecolor='black')
        ax2.axvline(x=0, color='red', linestyle='--', linewidth=2, label='零残差')
        ax2.set_xlabel('残差 (米)')
        ax2.set_ylabel('频数')
        ax2.set_title('残差分布')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # 3. 残差 vs 预测值
        ax3 = axes[1, 0]
        ax3.scatter(y_pred, residuals, alpha=0.7, color='purple')
        ax3.axhline(y=0, color='red', linestyle='--', linewidth=2)
        ax3.set_xlabel('预测值 (米)')
        ax3.set_ylabel('残差 (米)')
        ax3.set_title('残差 vs 预测值')
        ax3.grid(True, alpha=0.3)
        
        # 4. 性能指标柱状图
        ax4 = axes[1, 1]
        metrics = evaluation_results['metrics']
        
        metric_names = ['R²', 'RMSE', 'MAE', 'MAPE(%)']
        metric_values = [metrics['r2_score'], metrics['rmse'], metrics['mae'], metrics['mape']]
        
        bars = ax4.bar(metric_names, metric_values, alpha=0.7, 
                      color=['blue', 'orange', 'green', 'red'])
        ax4.set_ylabel('指标值')
        ax4.set_title('模型性能指标')
        ax4.grid(True, alpha=0.3)
        
        # 添加数值标签
        for bar, value in zip(bars, metric_values):
            height = bar.get_height()
            ax4.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                    f'{value:.3f}', ha='center', va='bottom')
        
        plt.tight_layout()
        
        if save:
            plt.savefig(self.output_dir / '模型性能评估.png', dpi=300, bbox_inches='tight')
            print(f"模型性能评估图已保存")
        
        plt.show()
    
    def plot_feature_importance(self, importance_df: pd.DataFrame, save: bool = True):
        """可视化特征重要性"""
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle('特征重要性分析', fontsize=16, fontweight='bold')
        
        # 1. 综合特征重要性
        ax1 = axes[0, 0]
        top_features = importance_df.head(15)  # 显示前15个重要特征
        
        bars = ax1.barh(top_features.index, top_features['ensemble_importance'], alpha=0.7, color='skyblue')
        ax1.set_xlabel('综合重要性')
        ax1.set_title('综合特征重要性排序 (Top 15)')
        ax1.grid(True, alpha=0.3)
        
        # 2. XGBoost特征重要性
        if 'xgboost_importance' in importance_df.columns:
            ax2 = axes[0, 1]
            xgb_top = importance_df.nlargest(15, 'xgboost_importance')
            
            ax2.barh(xgb_top.index, xgb_top['xgboost_importance'], alpha=0.7, color='orange')
            ax2.set_xlabel('XGBoost重要性')
            ax2.set_title('XGBoost特征重要性 (Top 15)')
            ax2.grid(True, alpha=0.3)
        
        # 3. Elastic Net系数
        if 'elastic_net_coef' in importance_df.columns:
            ax3 = axes[1, 0]
            elastic_top = importance_df.nlargest(15, 'elastic_net_coef')
            
            bars = ax3.barh(elastic_top.index, elastic_top['elastic_net_coef'], alpha=0.7)
            ax3.set_xlabel('|Elastic Net系数|')
            ax3.set_title('Elastic Net特征系数 (Top 15)')
            ax3.grid(True, alpha=0.3)
        
        # 4. 不同方法的重要性对比 (散点图)
        ax4 = axes[1, 1]
        if 'xgboost_importance' in importance_df.columns and 'rf_importance' in importance_df.columns:
            ax4.scatter(importance_df['xgboost_importance'], importance_df['rf_importance'], 
                       alpha=0.7, color='purple')
            ax4.set_xlabel('XGBoost重要性')
            ax4.set_ylabel('Random Forest重要性')
            ax4.set_title('不同方法的特征重要性对比')
            ax4.grid(True, alpha=0.3)
            
            # 添加对角线
            max_val = max(importance_df['xgboost_importance'].max(), 
                         importance_df['rf_importance'].max())
            ax4.plot([0, max_val], [0, max_val], 'r--', alpha=0.5)
        
        plt.tight_layout()
        
        if save:
            plt.savefig(self.output_dir / '特征重要性分析.png', dpi=300, bbox_inches='tight')
            print(f"特征重要性分析图已保存")
        
        plt.show()
    
    def plot_shap_analysis(self, shap_data: Dict, save: bool = True):
        """可视化SHAP分析结果"""
        if shap_data is None:
            print("没有SHAP分析数据，跳过可视化")
            return
        
        shap_values = shap_data['shap_values']
        feature_names = shap_data['feature_names']
        
        fig, axes = plt.subplots(2, 1, figsize=(14, 12))
        fig.suptitle('SHAP特征解释分析', fontsize=16, fontweight='bold')
        
        # 1. SHAP汇总图
        ax1 = axes[0]
        plt.sca(ax1)
        shap.summary_plot(shap_values, feature_names=feature_names, show=False)
        ax1.set_title('SHAP特征重要性汇总')
        
        # 2. SHAP特征重要性条形图
        ax2 = axes[1]
        plt.sca(ax2)
        shap.summary_plot(shap_values, feature_names=feature_names, 
                         plot_type="bar", show=False)
        ax2.set_title('SHAP特征重要性排序')
        
        plt.tight_layout()
        
        if save:
            plt.savefig(self.output_dir / 'SHAP分析结果.png', dpi=300, bbox_inches='tight')
            print(f"SHAP分析结果图已保存")
        
        plt.show()

class LongJumpPerformanceAnalyzer:
    """立定跳远成绩分析主类 - 适配新的数据结构"""
    
    def __init__(self, config_path: Optional[str] = None):
        if config_path and Path(config_path).exists():
            with open(config_path, 'r', encoding='utf-8') as f:
                config_dict = yaml.safe_load(f)
            self.config = Config(**config_dict)
        else:
            self.config = Config()
        
        # 初始化各个组件
        self.data_loader = DataLoader(self.config)
        self.feature_engineering = FeatureEngineering(self.config)
        self.feature_selector = FeatureSelector(self.config)
        self.dimensionality_reducer = DimensionalityReducer(self.config)
        self.model = EnsembleModel(self.config)
        self.evaluator = ModelEvaluator(self.config)
        self.visualizer = Visualizer(self.config)
        
        # 存储数据和结果
        self.samples = []
        self.results = {}
    
    def load_all_data(self, pose_data_dir: str, physique_file: str, 
                     before_scores_file: str, after_scores_file: str):
        """加载所有数据"""
        self.samples = self.data_loader.load_all_data(
            pose_data_dir, physique_file, before_scores_file, after_scores_file
        )
        return self.samples
    
    def analyze_comprehensive(self) -> Dict:
        """综合分析流程"""
        print("\n" + "="*60)
        print("              开始综合分析流程")
        print("="*60)
        
        if not self.samples:
            raise ValueError("请先加载数据")
        
        # 1. 构建特征矩阵
        print("\n【步骤1】构建特征矩阵和目标向量...")
        X, y, sample_names = self.feature_engineering.build_feature_matrix(self.samples)
        
        if X.empty or len(y) == 0:
            raise ValueError("特征矩阵为空，请检查数据")
        
        print(f"特征矩阵: {X.shape}")
        print(f"目标向量: {len(y)}")
        print(f"特征列表: {list(X.columns)[:10]}...")  # 显示前10个特征
        
        # 保存原始特征信息
        self.results['original_features'] = {
            'feature_matrix': X,
            'target_vector': y,
            'sample_names': sample_names,
            'feature_names': X.columns.tolist()
        }
        
        # 2. 特征选择
        print("\n【步骤2】特征选择...")
        X_selected, selected_features, selection_results = self.feature_selector.select_features(X, y)
        
        self.results['feature_selection'] = selection_results
        self.visualizer.plot_feature_selection_results(selection_results)
        
        # 3. 主成分分析
        print("\n【步骤3】主成分分析降维...")
        X_pca, pca_results = self.dimensionality_reducer.apply_pca(X_selected)
        
        self.results['pca_analysis'] = pca_results
        self.visualizer.plot_pca_results(pca_results)
        
        # 选择是否使用PCA结果
        use_pca = True  # 可以根据需要调整
        X_final = X_pca if use_pca else X_selected
        print(f"最终特征矩阵: {X_final.shape}")
        
        # 4. 模型训练
        print("\n【步骤4】集成模型训练...")
        training_results = self.model.train_base_models(X_final, y)
        
        self.results['model_training'] = training_results
        
        # 5. 模型评估
        print("\n【步骤5】模型评估...")
        evaluation_results = self.evaluator.comprehensive_evaluation(
            self.model, X_final, y, sample_names
        )
        
        self.results['model_evaluation'] = evaluation_results
        self.visualizer.plot_model_performance(evaluation_results)
        
        # 6. 特征重要性分析
        print("\n【步骤6】特征重要性分析...")
        if use_pca:
            # 如果使用了PCA，需要将重要性映射回原始特征
            feature_names = X_final.columns.tolist()
        else:
            feature_names = selected_features
        
        importance_df = self.model.get_feature_importance(feature_names)
        self.results['feature_importance'] = importance_df
        self.visualizer.plot_feature_importance(importance_df)
        
        # 7. SHAP分析
        print("\n【步骤7】SHAP解释性分析...")
        shap_data = evaluation_results.get('shap_analysis')
        if shap_data:
            self.visualizer.plot_shap_analysis(shap_data)
        
        print("\n" + "="*60)
        print("              综合分析完成！")
        print("="*60)
        
        return self.results
    
    def generate_report(self) -> str:
        """生成分析报告"""
        print("\n" + "="*60)
        print("              生成分析报告")
        print("="*60)
        
        report = []
        report.append("# 立定跳远成绩影响因素分析报告\n")
        
        # 数据概况
        report.append("## 1. 数据概况")
        if 'original_features' in self.results:
            orig_data = self.results['original_features']
            report.append(f"- 样本数量: {len(orig_data['target_vector'])}")
            report.append(f"- 原始特征数: {len(orig_data['feature_names'])}")
            report.append(f"- 跳远成绩范围: {orig_data['target_vector'].min():.2f} - {orig_data['target_vector'].max():.2f} 米")
            report.append(f"- 跳远成绩均值: {orig_data['target_vector'].mean():.2f} ± {orig_data['target_vector'].std():.2f} 米\n")
        
        # 特征选择结果
        report.append("## 2. 特征选择结果")
        if 'feature_selection' in self.results:
            selection = self.results['feature_selection']
            report.append(f"- Lasso选择特征数: {len(selection['lasso_features'])}")
            report.append(f"- RFE选择特征数: {len(selection['rfe_features'])}")
            report.append(f"- 统计方法选择特征数: {len(selection['statistical_features'])}")
            report.append(f"- 最终选择特征数: {len(selection['final_features'])}")
            
            report.append("\n### 最终选择的关键特征:")
            for i, feature in enumerate(selection['final_features'][:10], 1):
                report.append(f"{i}. {feature}")
            report.append("")
        
        # 降维结果
        report.append("## 3. 主成分分析结果")
        if 'pca_analysis' in self.results:
            pca = self.results['pca_analysis']
            report.append(f"- 保留主成分数: {pca['n_components']}")
            report.append(f"- 累积解释方差: {pca['cumulative_variance_ratio'][-1]:.4f}")
            
            report.append("\n### 各主成分贡献:")
            for i, ratio in enumerate(pca['explained_variance_ratio'], 1):
                report.append(f"PC{i}: {ratio:.4f} ({ratio*100:.2f}%)")
            report.append("")
        
        # 模型性能
        report.append("## 4. 模型性能")
        if 'model_evaluation' in self.results:
            metrics = self.results['model_evaluation']['metrics']
            report.append(f"- R² Score: {metrics['r2_score']:.4f}")
            report.append(f"- RMSE: {metrics['rmse']:.4f} 米")
            report.append(f"- MAE: {metrics['mae']:.4f} 米")
            report.append(f"- MAPE: {metrics['mape']:.2f}%\n")
        
        # 交叉验证结果
        if 'model_training' in self.results:
            cv_results = self.results['model_training']['cv_results']
            report.append("### 交叉验证结果:")
            for model_name, cv_data in cv_results.items():
                report.append(f"- {model_name}: R² = {cv_data['cv_r2_mean']:.4f} ± {cv_data['cv_r2_std']:.4f}")
            report.append("")
        
        # 特征重要性
        report.append("## 5. 关键影响因素")
        if 'feature_importance' in self.results:
            importance_df = self.results['feature_importance']
            report.append("### 最重要的10个特征:")
            
            top_features = importance_df.head(10)
            for i, (feature, row) in enumerate(top_features.iterrows(), 1):
                importance = row['ensemble_importance']
                report.append(f"{i}. {feature}: {importance:.4f}")
            report.append("")
        
        # 结论与建议
        report.append("## 6. 结论与建议")
        if 'model_evaluation' in self.results:
            r2 = self.results['model_evaluation']['metrics']['r2_score']
            if r2 > 0.8:
                report.append("- 模型预测效果优秀，能够很好地解释跳远成绩的变化")
            elif r2 > 0.6:
                report.append("- 模型预测效果良好，能够较好地解释跳远成绩的变化")
            else:
                report.append("- 模型预测效果一般，可能需要更多特征或改进模型")
        
        report.append("- 建议重点关注排名靠前的影响因素进行针对性训练")
        report.append("- 可以基于模型结果为运动员制定个性化训练方案")
        
        # 保存报告
        report_text = "\n".join(report)
        
        with open(self.visualizer.output_dir / "分析报告.md", 'w', encoding='utf-8') as f:
            f.write(report_text)
        
        print("分析报告已保存至: results/分析报告.md")
        print("\n报告预览:")
        print("-" * 40)
        print(report_text)
        
        return report_text
    
    def save_results(self):
        """保存分析结果"""
        print("保存分析结果...")
        
        # 保存模型
        if hasattr(self.model, 'models'):
            model_path = self.visualizer.output_dir / "trained_models.pkl"
            joblib.dump(self.model, model_path)
            print(f"模型已保存至: {model_path}")
        
        # 保存特征重要性
        if 'feature_importance' in self.results:
            importance_path = self.visualizer.output_dir / "feature_importance.csv"
            self.results['feature_importance'].to_csv(importance_path, encoding='utf-8')
            print(f"特征重要性已保存至: {importance_path}")
        
        # 保存配置
        config_path = self.visualizer.output_dir / "config.yaml"
        with open(config_path, 'w', encoding='utf-8') as f:
            yaml.dump(self.config.__dict__, f, default_flow_style=False, allow_unicode=True)
        print(f"配置已保存至: {config_path}")
        
        # 保存结果摘要
        results_summary = {
            'model_performance': self.results.get('model_evaluation', {}).get('metrics', {}),
            'selected_features': self.results.get('feature_selection', {}).get('final_features', []),
            'pca_components': self.results.get('pca_analysis', {}).get('n_components', 0)
        }
        
        summary_path = self.visualizer.output_dir / "results_summary.json"
        with open(summary_path, 'w', encoding='utf-8') as f:
            json.dump(results_summary, f, ensure_ascii=False, indent=2)
        print(f"结果摘要已保存至: {summary_path}")

# 主函数
def main():
    """主函数 - 使用配置文件"""
    
    # 使用配置文件创建分析器
    analyzer = LongJumpPerformanceAnalyzer()
    
    try:
        # 从配置文件读取数据路径
        samples = analyzer.load_all_data(
            pose_data_dir="E:\比赛\数学建模(2025)\比赛\E题\excel_data\附件3",
            physique_file="E:\比赛\数学建模(2025)\比赛\E题\附件\附件4.xlsx",
            before_scores_file="E:\比赛\数学建模(2025)\比赛\E题\附件\附件3\姿势调整前\运动者姿势调整前的跳远成绩.txt",
            after_scores_file="E:\比赛\数学建模(2025)\比赛\E题\附件\附件3\姿势调整后\运动者姿势调整后的跳远成绩.txt",
        )
        
        print(f"\n成功加载 {len(samples)} 个样本")
        
        # 2. 综合分析
        results = analyzer.analyze_comprehensive()
        
        # 3. 生成报告
        analyzer.generate_report()
        
        # 4. 保存结果
        analyzer.save_results()
        
        return analyzer
        
    except Exception as e:
        print(f"分析过程中出现错误: {e}")
        return None

if __name__ == "__main__":
    analyzer = main()
