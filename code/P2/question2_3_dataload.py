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
from sklearn.model_selection import cross_val_score, KFold, GridSearchCV
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
import xgboost as xgb
import shap
from scipy.stats import pearsonr
from scipy.signal import savgol_filter
from scipy.interpolate import CubicSpline
from sklearn.cluster import KMeans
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
    output_dir: str = "results_1"
    
    # 特征提取配置
    key_joints: List[int] = None
    biomech_features: List[str] = None
    time_window: int = 5
    
    # 模型配置
    model_params: Dict = None
    
    # 处理配置
    normalization_method: str = "standard"
    pca_variance_ratio: float = 0.85
    feature_selection_k: int = 15
    
    # 运动阶段检测配置
    phase_detection: Dict = None
    
    def __post_init__(self):
        if self.data_paths is None:
            self.data_paths = {
                "pose_data_dir": "E:\比赛\数学建模(2025)\比赛\E题\excel_data\附件3",
                "physique_file": "E:\比赛\数学建模(2025)\比赛\E题\附件\附件4.xlsx", 
                "before_scores_file": "E:\比赛\数学建模(2025)\比赛\E题\附件\附件3\姿势调整前\运动者姿势调整前的跳远成绩.txt",
                "after_scores_file": "E:\比赛\数学建模(2025)\比赛\E题\附件\附件3\姿势调整后\运动者姿势调整后的跳远成绩.txt"
            }
            
        if self.key_joints is None:
            self.key_joints = [0, 12, 14, 16, 24, 26, 28, 29, 30]
        
        if self.biomech_features is None:
            self.biomech_features = [
                'ankle_angle', 'knee_angle', 'hip_angle', 'arm_angle',
                'takeoff_angle', 'forward_angle', 'extend_angle', 'landing_angle'
            ]
        
        if self.phase_detection is None:
            self.phase_detection = {
                'method': 'advanced',  # advanced, fixed_ratio
                'window_size': 7,
                'polyorder': 2,
                'initial_height_threshold': 10,
                'velocity_threshold': 0.1,
                'n_clusters': 5,
                'frame_rate': 30
            }
        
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
                    'random_state': 42,
                    'max_iter': 2000
                },
                'random_forest': {
                    'n_estimators': 100,
                    'max_depth': 5,
                    'random_state': 42
                }
            }

class AdvancedPhaseDetector:
    """先进的运动阶段检测器 - 基于问题一的算法"""
    
    def __init__(self, config: Config):
        self.config = config
        self.phase_config = config.phase_detection
    
    def preprocess_pose_data(self, data: pd.DataFrame) -> pd.DataFrame:
        """数据预处理：平滑处理和缺失值填补"""
        smoothed_data = data.copy()
        window_size = self.phase_config['window_size']
        polyorder = self.phase_config['polyorder']
        
        # Savitzky-Golay滤波平滑
        for col in data.columns[1:]:  # 跳过帧号
            if data[col].notna().sum() > window_size:  # 确保有足够的非空值
                try:
                    smoothed_data[col] = savgol_filter(
                        data[col].fillna(method='ffill').fillna(method='bfill'), 
                        window_size, polyorder, mode='nearest'
                    )
                except:
                    smoothed_data[col] = data[col].fillna(method='ffill').fillna(method='bfill')
        
        # 三次样条插值填补缺失值
        for col in smoothed_data.columns[1:]:
            mask = smoothed_data[col].isna()
            if mask.any() and mask.sum() < len(smoothed_data) - 3:  # 确保有足够的非空值
                try:
                    x = smoothed_data.index[~mask]
                    y = smoothed_data[col][~mask]
                    if len(x) >= 3:
                        cs = CubicSpline(x, y)
                        smoothed_data[col][mask] = cs(smoothed_data.index[mask])
                except:
                    smoothed_data[col] = smoothed_data[col].fillna(method='ffill').fillna(method='bfill')
        
        return smoothed_data
    
    def select_keypoints(self, data: pd.DataFrame) -> List[int]:
        """使用K-means聚类选择对运动状态敏感的关键点"""
        n_clusters = self.phase_config['n_clusters']
        frame_rate = self.phase_config['frame_rate']
        
        # 提取轨迹特征
        features = []
        valid_keypoints = []
        
        for i in range(33):
            x_col = f'{i}_X'
            y_col = f'{i}_Y'
            
            if x_col in data.columns and y_col in data.columns:
                x = data[x_col].values
                y = data[y_col].values
                
                if len(x) > 1 and not (np.isnan(x).all() or np.isnan(y).all()):
                    v_y = np.diff(y) / (1/frame_rate)
                    a_y = np.diff(v_y) / (1/frame_rate) if len(v_y) > 1 else np.zeros_like(v_y)
                    
                    # 特征：Y坐标标准差、速度均值、加速度标准差
                    feature = [
                        np.std(y[~np.isnan(y)]) if not np.isnan(y).all() else 0,
                        np.mean(np.abs(v_y[~np.isnan(v_y)])) if not np.isnan(v_y).all() else 0,
                        np.std(a_y[~np.isnan(a_y)]) if len(a_y) > 0 and not np.isnan(a_y).all() else 0
                    ]
                    features.append(feature)
                    valid_keypoints.append(i)
        
        if len(features) < n_clusters:
            # 如果特征不够，使用默认关键点
            return self.config.key_joints
        
        # K-means聚类
        try:
            kmeans = KMeans(n_clusters=min(n_clusters, len(features)), random_state=42)
            labels = kmeans.fit_predict(features)
            
            # 优先选择下肢关键点
            selected_keypoints = []
            lower_body_points = [i for i in range(20, 33) if i in valid_keypoints]
            
            for i in lower_body_points:
                if len(selected_keypoints) < n_clusters:
                    selected_keypoints.append(i)
            
            # 补充其他关键点
            for i, keypoint in enumerate(valid_keypoints):
                if len(selected_keypoints) < n_clusters and keypoint not in selected_keypoints:
                    selected_keypoints.append(keypoint)
            
            return selected_keypoints[:n_clusters] if selected_keypoints else self.config.key_joints
            
        except:
            return self.config.key_joints
    
    def calculate_center_of_mass(self, data: pd.DataFrame, selected_keypoints: List[int]) -> Tuple[np.ndarray, np.ndarray]:
        """计算重心坐标"""
        mass_ratios = {i: 1/len(selected_keypoints) for i in selected_keypoints}
        
        com_x, com_y = [], []
        total_mass = sum(mass_ratios.values())
        
        for idx in data.index:
            x_c, y_c = 0, 0
            valid_mass = 0
            
            for i in selected_keypoints:
                x_col = f'{i}_X'
                y_col = f'{i}_Y'
                
                if x_col in data.columns and y_col in data.columns:
                    x_val = data.loc[idx, x_col]
                    y_val = data.loc[idx, y_col]
                    
                    if not (np.isnan(x_val) or np.isnan(y_val)):
                        mass = mass_ratios[i]
                        x_c += mass * x_val
                        y_c += mass * y_val
                        valid_mass += mass
            
            if valid_mass > 0:
                com_x.append(x_c / valid_mass)
                com_y.append(y_c / valid_mass)
            else:
                # 如果当前帧没有有效数据，使用前一帧的值
                com_x.append(com_x[-1] if com_x else 0)
                com_y.append(com_y[-1] if com_y else 0)
        
        return np.array(com_x), np.array(com_y)
    
    def detect_takeoff_landing_advanced(self, com_y: np.ndarray) -> Tuple[Optional[int], Optional[int]]:
        """改进的起跳和落地时刻检测"""
        if len(com_y) < 10:  # 数据太少
            return None, None
        
        frame_rate = self.phase_config['frame_rate']
        initial_height_threshold = self.phase_config['initial_height_threshold']
        velocity_threshold = self.phase_config['velocity_threshold']
        
        try:
            dt = 1 / frame_rate
            
            # 平滑Y坐标
            window_length = min(7, len(com_y) // 2 * 2 + 1)
            com_y_smooth = savgol_filter(com_y, window_length=window_length, polyorder=2, mode='nearest')
            
            # 计算速度和加速度
            v_y = np.diff(com_y_smooth) / dt
            a_y = np.diff(v_y) / dt if len(v_y) > 1 else np.zeros_like(v_y)
            
            # 起跳检测：速度从负到正且加速度峰值
            takeoff_candidates = []
            for i in range(len(v_y) - 1):
                if (v_y[i] < -velocity_threshold and v_y[i+1] > velocity_threshold):
                    takeoff_candidates.append(i)
            
            if not takeoff_candidates:
                # 如果没有找到明显的起跳点，使用速度最大变化点
                if len(v_y) > 0:
                    velocity_changes = np.abs(np.diff(v_y))
                    takeoff_frame = np.argmax(velocity_changes) + 1
                else:
                    takeoff_frame = len(com_y) // 3  # 回退到固定比例
            else:
                # 选择加速度最大的候选点
                if len(a_y) > 0:
                    valid_candidates = [c for c in takeoff_candidates if c < len(a_y)]
                    if valid_candidates:
                        takeoff_frame = valid_candidates[np.argmax([a_y[c] if c < len(a_y) else 0 for c in valid_candidates])]
                    else:
                        takeoff_frame = takeoff_candidates[0]
                else:
                    takeoff_frame = takeoff_candidates[0]
            
            # 落地检测：Y坐标接近初始高度且速度从正到负
            initial_y = com_y_smooth[0]
            landing_frame = None
            
            if takeoff_frame is not None and takeoff_frame < len(com_y_smooth) - 5:
                for i in range(takeoff_frame + 5, len(com_y_smooth)):
                    # 检查高度条件
                    height_condition = (
                        com_y_smooth[i] < initial_y + initial_height_threshold and
                        com_y_smooth[i] > initial_y - initial_height_threshold
                    )
                    
                    # 检查速度条件（如果有足够的数据）
                    velocity_condition = True
                    if i-1 < len(v_y) and i < len(v_y):
                        velocity_condition = v_y[i-1] > velocity_threshold and v_y[i] < -velocity_threshold
                    
                    if height_condition and velocity_condition:
                        landing_frame = i
                        break
                
                # 如果没有找到落地点，使用固定比例
                if landing_frame is None:
                    landing_frame = min(len(com_y) * 2 // 3, len(com_y) - 1)
            
            # 验证结果
            if takeoff_frame is not None and landing_frame is not None:
                if landing_frame <= takeoff_frame:
                    landing_frame = min(takeoff_frame + 10, len(com_y) - 1)
            
            return takeoff_frame, landing_frame
            
        except Exception as e:
            print(f"高级检测失败: {e}, 使用固定比例")
            # 回退到固定比例
            total_frames = len(com_y)
            takeoff_frame = total_frames // 3
            landing_frame = total_frames * 2 // 3
            return takeoff_frame, landing_frame
    
    def detect_phases(self, pose_data: pd.DataFrame) -> Tuple[Optional[int], Optional[int]]:
        """运动阶段检测主函数"""
        print(f"    使用{self.phase_config['method']}方法检测运动阶段...")
        
        if self.phase_config['method'] == 'advanced':
            try:
                # 预处理数据
                processed_data = self.preprocess_pose_data(pose_data)
                
                # 选择关键点
                selected_keypoints = self.select_keypoints(processed_data)
                print(f"    选择的关键点: {selected_keypoints}")
                
                # 计算重心
                com_x, com_y = self.calculate_center_of_mass(processed_data, selected_keypoints)
                
                # 检测起跳落地
                takeoff_frame, landing_frame = self.detect_takeoff_landing_advanced(com_y)
                
                return takeoff_frame, landing_frame
                
            except Exception as e:
                print(f"    高级检测失败: {e}, 使用固定比例方法")
                total_frames = len(pose_data)
                return total_frames // 3, total_frames * 2 // 3
        else:
            # 固定比例方法
            total_frames = len(pose_data)
            return total_frames // 3, total_frames * 2 // 3

class DataLoader:
    """改进的数据加载器"""
    
    def __init__(self, config: Config):
        self.config = config
        self.phase_detector = AdvancedPhaseDetector(config)
        
    def parse_filename(self, filename: str) -> Optional[Tuple[str, str]]:
        """解析文件名，提取运动者信息和测试次数"""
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
        
        # 数据清洗
        frame_col = df.columns[0]
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        data_cols = [col for col in numeric_cols if col != frame_col]
        
        # 填补缺失值
        for col in data_cols:
            df[col] = df[col].interpolate(method='linear')
            df[col] = df[col].fillna(method='ffill').fillna(method='bfill')
        
        # 处理无穷大值
        df = df.replace([np.inf, -np.inf], np.nan)
        df = df.fillna(0)
        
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
        """解析成绩文本"""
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
                parts = line.split()
                if len(parts) >= 2:
                    test_number = parts[0]
                    score_text = parts[1]
                    
                    try:
                        score = float(score_text.replace('米', ''))
                        performance_data[current_athlete].append((test_number, score))
                    except ValueError:
                        print(f"警告: 无法解析成绩 '{score_text}' 在行 '{line}'")
        
        return performance_data
    
    def load_performance_data(self, before_file: str, after_file: str) -> Dict:
        """加载并解析成绩数据"""
        print("加载并解析成绩数据...")
        
        with open(before_file, 'r', encoding='utf-8') as f:
            before_content = f.read()
        
        with open(after_file, 'r', encoding='utf-8') as f:
            after_content = f.read()
        
        before_scores = self.parse_performance_text(before_content, is_after=False)
        after_scores = self.parse_performance_text(after_content, is_after=True)
        
        print(f"调整前成绩解析完成: {len(before_scores)} 个运动者")
        print(f"调整后成绩解析完成: {len(after_scores)} 个运动者")
        
        for athlete, tests in before_scores.items():
            print(f"  {athlete} 调整前: {len(tests)} 次测试")
        
        for athlete, tests in after_scores.items():
            print(f"  {athlete} 调整后: {len(tests)} 次测试")
        
        return {
            'before': before_scores,
            'after': after_scores
        }
    
    def find_pose_files(self, pose_data_dir: str) -> Dict[str, Dict[str, List[str]]]:
        """查找所有姿态数据文件并分类"""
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
        """匹配姿态数据和成绩数据"""
        print("匹配姿态数据和成绩数据...")
        
        samples = []
        
        for condition in ['before', 'after']:
            condition_name = "调整前" if condition == 'before' else "调整后"
            
            scores_data = performance_data[condition]
            files_data = pose_files[condition]
            
            print(f"\n处理{condition_name}数据:")
            
            for athlete_name in scores_data.keys():
                print(f"  处理{athlete_name}:")
                
                athlete_scores = dict(scores_data[athlete_name])
                athlete_files = files_data.get(athlete_name, [])
                
                for file_path in athlete_files:
                    parsed = self.parse_filename(Path(file_path).name)
                    if parsed:
                        _, test_number = parsed
                        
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
        """加载所有数据并返回样本列表"""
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
        
        # 5. 为每个样本加载数据和检测运动阶段
        print("\n开始处理每个样本...")
        
        completed_samples = []
        
        for i, sample in enumerate(matched_samples, 1):
            print(f"\n处理样本 {i}/{len(matched_samples)}: {sample['sample_id']}")
            
            try:
                # 加载姿态数据
                pose_data = self.load_pose_data(sample['pose_file'])
                
                # 使用先进的运动阶段检测
                takeoff_frame, landing_frame = self.phase_detector.detect_phases(pose_data)
                
                if takeoff_frame is None or landing_frame is None:
                    print(f"    警告: 无法检测运动阶段，跳过样本")
                    continue
                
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
    """生物力学特征提取器 - 改进版"""
    
    def __init__(self, config: Config):
        self.config = config
        
    def calculate_joint_angle(self, p1: np.ndarray, p2: np.ndarray, p3: np.ndarray) -> float:
        """计算三点构成的关节角度"""
        try:
            v1 = p1 - p2
            v2 = p3 - p2
            
            norm1 = np.linalg.norm(v1)
            norm2 = np.linalg.norm(v2)
            
            if norm1 == 0 or norm2 == 0:
                return 45.0  # 默认角度
            
            cos_angle = np.dot(v1, v2) / (norm1 * norm2)
            cos_angle = np.clip(cos_angle, -1.0, 1.0)
            angle = np.arccos(cos_angle)
            
            return np.degrees(angle)
        except:
            return 45.0  # 默认角度
    
    def extract_key_angles(self, pose_data: pd.DataFrame, frame_idx: int) -> Dict[str, float]:
        """提取关键角度特征"""
        angles = {}
        
        # 获取关键点坐标
        def get_point(idx):
            x_col = f"{idx}_X"
            y_col = f"{idx}_Y"
            if x_col in pose_data.columns and y_col in pose_data.columns:
                x = pose_data.iloc[frame_idx][x_col]
                y = pose_data.iloc[frame_idx][y_col]
                if not (np.isnan(x) or np.isnan(y) or np.isinf(x) or np.isinf(y)):
                    return np.array([x, y])
            return None
        
        try:
            # 踝关节角度 (24-26-28)
            p24, p26, p28 = get_point(24), get_point(26), get_point(28)
            if all(p is not None for p in [p24, p26, p28]):
                angles['ankle_angle'] = self.calculate_joint_angle(p24, p26, p28)
            else:
                angles['ankle_angle'] = 45.0
            
            # 膝关节角度 (22-24-26，如果没有22用12代替)
            p22, p12 = get_point(22), get_point(12)
            p_upper = p22 if p22 is not None else p12
            if p_upper is not None and p24 is not None and p26 is not None:
                angles['knee_angle'] = self.calculate_joint_angle(p_upper, p24, p26)
            else:
                angles['knee_angle'] = 45.0
            
            # 髋关节角度 (12-24-26)
            if all(p is not None for p in [p12, p24, p26]):
                angles['hip_angle'] = self.calculate_joint_angle(p12, p24, p26)
            else:
                angles['hip_angle'] = 45.0
            
            # 臂关节角度 (12-14-16)
            p14, p16 = get_point(14), get_point(16)
            if all(p is not None for p in [p12, p14, p16]):
                angles['arm_angle'] = self.calculate_joint_angle(p12, p14, p16)
            else:
                angles['arm_angle'] = 45.0
            
            # 起跳角度（重心与地面夹角的近似）
            if p12 is not None and p24 is not None:
                center_point = (p12 + p24) / 2
                p30 = get_point(30)
                if p30 is not None:
                    ground_vector = np.array([1, 0])
                    body_vector = center_point - p30
                    norm_body = np.linalg.norm(body_vector)
                    if norm_body > 0:
                        cos_takeoff = np.dot(body_vector, ground_vector) / norm_body
                        angles['takeoff_angle'] = np.degrees(np.arccos(np.clip(abs(cos_takeoff), 0, 1)))
                    else:
                        angles['takeoff_angle'] = 45.0
                else:
                    angles['takeoff_angle'] = 45.0
            else:
                angles['takeoff_angle'] = 45.0
            
            # 前屈角度（躯干角度）
            p0 = get_point(0)
            if p0 is not None and p24 is not None:
                vertical_vector = np.array([0, -1])
                trunk_vector = p0 - p24
                norm_trunk = np.linalg.norm(trunk_vector)
                if norm_trunk > 0:
                    cos_forward = np.dot(trunk_vector, vertical_vector) / norm_trunk
                    angles['forward_angle'] = np.degrees(np.arccos(np.clip(abs(cos_forward), 0, 1)))
                else:
                    angles['forward_angle'] = 45.0
            else:
                angles['forward_angle'] = 45.0
            
            # 前伸角度（大腿小腿夹角）
            if all(p is not None for p in [p26, p28, p30]):
                angles['extend_angle'] = self.calculate_joint_angle(p26, p28, p30)
            else:
                angles['extend_angle'] = 45.0
            
            # 落地角度（脚与地面夹角）
            if p30 is not None and p28 is not None:
                foot_vector = p30 - p28
                ground_vector = np.array([1, 0])
                norm_foot = np.linalg.norm(foot_vector)
                if norm_foot > 0:
                    cos_landing = np.dot(foot_vector, ground_vector) / norm_foot
                    angles['landing_angle'] = np.degrees(np.arccos(np.clip(abs(cos_landing), 0, 1)))
                else:
                    angles['landing_angle'] = 45.0
            else:
                angles['landing_angle'] = 45.0
            
        except Exception as e:
            print(f"角度计算出错: {e}")
            # 如果计算失败，使用默认值
            for angle_name in self.config.biomech_features:
                if angle_name not in angles:
                    angles[angle_name] = 45.0
        
        return angles
    
    def extract_gesture_features(self, pose_data: pd.DataFrame, takeoff_frame: int, landing_frame: int) -> Dict[str, float]:
        """提取姿势特征"""
        features = {}
        
        # 初始化累积变量
        hand_amplitude = 0
        hand_angle_change = 0
        leg_amplitude = 0
        leg_angle_change = 0
        trunk_amplitude = 0
        trunk_angle_change = 0
        
        prev_hand_angle = None
        prev_leg_angle = None
        prev_trunk_angle = None
        
        for t in range(takeoff_frame, min(landing_frame + 1, len(pose_data))):
            try:
                # 获取坐标，处理缺失值
                def get_coord(idx, coord):
                    col = f'{idx}_{coord}'
                    if col in pose_data.columns:
                        val = pose_data.iloc[t][col]
                        return val if not (np.isnan(val) or np.isinf(val)) else 0
                    return 0
                
                # 手部动作 (14-12, 16-14)
                x14, y14 = get_coord(14, 'X'), get_coord(14, 'Y')
                x12, y12 = get_coord(12, 'X'), get_coord(12, 'Y')
                x16, y16 = get_coord(16, 'X'), get_coord(16, 'Y')
                
                hand_amplitude += np.sqrt((x14 - x12)**2 + (y14 - y12)**2)
                
                curr_hand_angle = np.arctan2(y16 - y14, x16 - x14)
                if prev_hand_angle is not None:
                    angle_diff = abs(curr_hand_angle - prev_hand_angle)
                    # 处理角度跳跃
                    if angle_diff > np.pi:
                        angle_diff = 2 * np.pi - angle_diff
                    hand_angle_change += angle_diff
                prev_hand_angle = curr_hand_angle
                
                # 腿部动作 (24-26, 26-28)
                x24, y24 = get_coord(24, 'X'), get_coord(24, 'Y')
                x26, y26 = get_coord(26, 'X'), get_coord(26, 'Y')
                x28, y28 = get_coord(28, 'X'), get_coord(28, 'Y')
                
                leg_amplitude += np.sqrt((x24 - x26)**2 + (y24 - y26)**2)
                
                curr_leg_angle = np.arctan2(y26 - y28, x26 - x28)
                if prev_leg_angle is not None:
                    angle_diff = abs(curr_leg_angle - prev_leg_angle)
                    if angle_diff > np.pi:
                        angle_diff = 2 * np.pi - angle_diff
                    leg_angle_change += angle_diff
                prev_leg_angle = curr_leg_angle
                
                # 腰部动作 (0-12, 12-24)
                x0, y0 = get_coord(0, 'X'), get_coord(0, 'Y')
                
                trunk_amplitude += np.sqrt((x0 - x12)**2 + (y0 - y12)**2)
                
                curr_trunk_angle = np.arctan2(y12 - y24, x12 - x24)
                if prev_trunk_angle is not None:
                    angle_diff = abs(curr_trunk_angle - prev_trunk_angle)
                    if angle_diff > np.pi:
                        angle_diff = 2 * np.pi - angle_diff
                    trunk_angle_change += angle_diff
                prev_trunk_angle = curr_trunk_angle
                    
            except Exception:
                continue
        
        # 标准化特征值
        frame_count = max(1, landing_frame - takeoff_frame + 1)
        features['hand_gesture'] = (hand_amplitude + hand_angle_change) / frame_count
        features['leg_gesture'] = (leg_amplitude + leg_angle_change) / frame_count
        features['trunk_gesture'] = (trunk_amplitude + trunk_angle_change) / frame_count
        
        # 处理异常值
        for key in features:
            if np.isnan(features[key]) or np.isinf(features[key]):
                features[key] = 0.0
        
        return features
    
    def extract_kinematics_features(self, pose_data: pd.DataFrame, takeoff_frame: int, landing_frame: int) -> Dict[str, float]:
        """提取运动学特征"""
        features = {}
        
        # 计算重心轨迹
        center_of_gravity = []
        for t in range(takeoff_frame, min(landing_frame + 1, len(pose_data))):
            try:
                # 修复：正确计算所有关节点的重心
                x_coords = []
                y_coords = []
                
                for i in range(33):
                    x_col = f'{i}_X'
                    y_col = f'{i}_Y'
                    
                    if x_col in pose_data.columns and y_col in pose_data.columns:
                        x_val = pose_data.iloc[t][x_col]
                        y_val = pose_data.iloc[t][y_col]
                        
                        if not (np.isnan(x_val) or np.isinf(x_val) or np.isnan(y_val) or np.isinf(y_val)):
                            x_coords.append(x_val)
                            y_coords.append(y_val)
                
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
            
            # 过滤异常值
            velocity_magnitude = velocity_magnitude[~np.isnan(velocity_magnitude)]
            velocity_magnitude = velocity_magnitude[~np.isinf(velocity_magnitude)]
            
            if len(velocity_magnitude) > 0:
                features['max_velocity'] = np.max(velocity_magnitude)
                features['avg_velocity'] = np.mean(velocity_magnitude)
            else:
                features['max_velocity'] = 0
                features['avg_velocity'] = 0
            
            # X, Y方向速度
            if len(velocity) > 0:
                vel_x_clean = velocity[:, 0][~np.isnan(velocity[:, 0])]
                vel_y_clean = velocity[:, 1][~np.isnan(velocity[:, 1])]
                
                features['velocity_x_max'] = np.max(np.abs(vel_x_clean)) if len(vel_x_clean) > 0 else 0
                features['velocity_y_max'] = np.max(np.abs(vel_y_clean)) if len(vel_y_clean) > 0 else 0
            else:
                features['velocity_x_max'] = 0
                features['velocity_y_max'] = 0
            
            # 加速度特征
            if len(velocity) > 1:
                acceleration = np.diff(velocity, axis=0)
                acceleration_magnitude = np.linalg.norm(acceleration, axis=1)
                
                # 过滤异常值
                acceleration_magnitude = acceleration_magnitude[~np.isnan(acceleration_magnitude)]
                acceleration_magnitude = acceleration_magnitude[~np.isinf(acceleration_magnitude)]
                
                if len(acceleration_magnitude) > 0:
                    features['max_acceleration'] = np.max(acceleration_magnitude)
                    features['avg_acceleration'] = np.mean(acceleration_magnitude)
                else:
                    features['max_acceleration'] = 0
                    features['avg_acceleration'] = 0
            else:
                features['max_acceleration'] = 0
                features['avg_acceleration'] = 0
            
            # 轨迹特征
            total_distance = np.sum(velocity_magnitude) if len(velocity_magnitude) > 0 else 0
            horizontal_distance = abs(cog[-1, 0] - cog[0, 0]) if not np.isnan(cog[-1, 0] - cog[0, 0]) else 0
            vertical_displacement = abs(cog[-1, 1] - cog[0, 1]) if not np.isnan(cog[-1, 1] - cog[0, 1]) else 0
            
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
        
        # 最终检查，确保没有NaN或Inf值
        for key in features:
            if np.isnan(features[key]) or np.isinf(features[key]):
                features[key] = 0.0
        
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
        
        try:
            # 基础特征
            features['age'] = float(row['年龄 (岁)']) if not pd.isna(row['年龄 (岁)']) else 20
            features['height'] = float(row['身高 (cm)']) if not pd.isna(row['身高 (cm)']) else 170
            features['weight'] = float(row['体重 (kg)']) if not pd.isna(row['体重 (kg)']) else 60
            features['body_fat_rate'] = float(row['体脂率 (%)']) if not pd.isna(row['体脂率 (%)']) else 15
            features['muscle_weight'] = float(row['肌肉重量 (kg)']) if not pd.isna(row['肌肉重量 (kg)']) else 30
            features['bone_weight'] = float(row['骨量 (kg)']) if not pd.isna(row['骨量 (kg)']) else 3
            features['water_rate'] = float(row['水分率 (%)']) if not pd.isna(row['水分率 (%)']) else 60
            features['metabolism'] = float(row['基础代谢 (kcal)']) if not pd.isna(row['基础代谢 (kcal)']) else 1500
            
            # 性别编码
            features['gender'] = 1 if row['性别'] == '男' else 0
            
            # 派生特征
            features['bmi'] = features['weight'] / (features['height'] / 100) ** 2
            features['muscle_rate'] = (features['muscle_weight'] / features['weight']) * 100
            features['explosive_index'] = (features['muscle_weight'] / features['weight']) * (features['metabolism'] / 1000)
            features['body_density'] = features['weight'] / (features['height'] / 100) ** 3
            features['muscle_bone_ratio'] = features['muscle_weight'] / features['bone_weight'] if features['bone_weight'] > 0 else 10
            
            # 检查异常值并修正
            for key, value in features.items():
                if np.isnan(value) or np.isinf(value):
                    features[key] = self._get_default_physique_features()[key]
            
        except Exception as e:
            print(f"体质特征提取错误: {e}")
            return self._get_default_physique_features()
        
        return features
    
    def _get_default_physique_features(self) -> Dict[str, float]:
        """默认体质特征"""
        return {
            'age': 20.0, 'height': 170.0, 'weight': 60.0, 'body_fat_rate': 15.0,
            'muscle_weight': 30.0, 'bone_weight': 3.0, 'water_rate': 60.0,
            'metabolism': 1500.0, 'gender': 1.0, 'bmi': 20.8, 'muscle_rate': 50.0,
            'explosive_index': 30.0, 'body_density': 0.2, 'muscle_bone_ratio': 10.0
        }

class FeatureEngineering:
    """特征工程主类"""
    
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
            if 0 <= frame < len(pose_data):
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
        """从样本列表构建特征矩阵"""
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
                
                # 5. 检查并清理异常值
                cleaned_features = {}
                for key, value in combined_features.items():
                    if np.isnan(value) or np.isinf(value):
                        cleaned_features[key] = 0.0
                    else:
                        cleaned_features[key] = float(value)
                
                feature_list.append(cleaned_features)
                target_list.append(float(sample['score']))
                sample_names.append(sample['sample_id'])
                
            except Exception as e:
                print(f"    错误: 特征提取失败 - {e}")
                continue
        
        # 转换为DataFrame
        X = pd.DataFrame(feature_list)
        y = pd.Series(target_list)
        
        # 最终清理
        X = X.replace([np.inf, -np.inf], np.nan)
        X = X.fillna(0)
        
        print(f"特征矩阵构建完成: {X.shape}, 目标向量: {len(y)}")
        
        return X, y, sample_names

class FeatureSelector:
    """特征选择器 - 改进版"""
    
    def __init__(self, config: Config):
        self.config = config
        
    def select_features(self, X: pd.DataFrame, y: pd.Series) -> Tuple[pd.DataFrame, List[str], Dict]:
        """综合特征选择"""
        print("开始特征选择...")
        
        results = {}
        
        # 数据预处理
        X_clean = X.replace([np.inf, -np.inf], np.nan)
        X_clean = X_clean.fillna(0)
        
        # 1. Lasso特征选择 - 增加稳定性
        print("1. Lasso特征选择...")
        try:
            lasso = Lasso(alpha=0.01, random_state=42, max_iter=2000)
            lasso.fit(X_clean, y)
            
            lasso_selected = X_clean.columns[lasso.coef_ != 0].tolist()
            results['lasso_features'] = lasso_selected
            results['lasso_coefficients'] = dict(zip(X_clean.columns, lasso.coef_))
            
            print(f"Lasso选择的特征数: {len(lasso_selected)}")
        except Exception as e:
            print(f"Lasso特征选择失败: {e}")
            lasso_selected = X_clean.columns.tolist()[:self.config.feature_selection_k]
            results['lasso_features'] = lasso_selected
            results['lasso_coefficients'] = {col: 0.1 for col in X_clean.columns}
        
        # 2. 递归特征消除 (RFE) - 增加稳定性
        print("2. 递归特征消除...")
        try:
            rf_estimator = RandomForestRegressor(n_estimators=50, random_state=42)
            rfe = RFE(estimator=rf_estimator, n_features_to_select=self.config.feature_selection_k)
            rfe.fit(X_clean, y)
            
            rfe_selected = X_clean.columns[rfe.support_].tolist()
            results['rfe_features'] = rfe_selected
            results['rfe_ranking'] = dict(zip(X_clean.columns, rfe.ranking_))
            
            print(f"RFE选择的特征数: {len(rfe_selected)}")
        except Exception as e:
            print(f"RFE特征选择失败: {e}")
            rfe_selected = X_clean.columns.tolist()[:self.config.feature_selection_k]
            results['rfe_features'] = rfe_selected
            results['rfe_ranking'] = {col: 1 for col in rfe_selected}
        
        # 3. 统计选择 - 增加稳定性
        print("3. 统计特征选择...")
        try:
            selector = SelectKBest(score_func=f_regression, k=self.config.feature_selection_k)
            selector.fit(X_clean, y)
            
            statistical_selected = X_clean.columns[selector.get_support()].tolist()
            results['statistical_features'] = statistical_selected
            results['statistical_scores'] = dict(zip(X_clean.columns, selector.scores_))
            
            print(f"统计方法选择的特征数: {len(statistical_selected)}")
        except Exception as e:
            print(f"统计特征选择失败: {e}")
            statistical_selected = X_clean.columns.tolist()[:self.config.feature_selection_k]
            results['statistical_features'] = statistical_selected
            results['statistical_scores'] = {col: 1.0 for col in X_clean.columns}
        
        # 4. 综合选择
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
        results['feature_importance_summary'] = self._calculate_importance_summary(X_clean, y, final_features)
        
        print(f"最终选择的特征数: {len(final_features)}")
        print(f"最终特征: {final_features}")
        
        X_selected = X_clean[final_features]
        
        return X_selected, final_features, results
    
    def _calculate_importance_summary(self, X: pd.DataFrame, y: pd.Series, features: List[str]) -> Dict:
        """计算特征重要性摘要"""
        importance_summary = {}
        
        X_subset = X[features]
        
        # 计算与目标的相关性
        correlations = {}
        for feature in features:
            try:
                corr, p_value = pearsonr(X_subset[feature], y)
                correlations[feature] = {'correlation': corr, 'p_value': p_value}
            except:
                correlations[feature] = {'correlation': 0.0, 'p_value': 1.0}
        
        importance_summary['correlations'] = correlations
        
        return importance_summary

class DimensionalityReducer:
    """降维器 - 改进版"""
    
    def __init__(self, config: Config):
        self.config = config
        
    def apply_pca(self, X: pd.DataFrame) -> Tuple[pd.DataFrame, Dict]:
        """应用主成分分析"""
        print("应用主成分分析降维...")
        
        # 数据清理和标准化
        X_clean = X.replace([np.inf, -np.inf], np.nan)
        X_clean = X_clean.fillna(0)
        
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X_clean)
        
        # PCA
        pca = PCA()
        X_pca = pca.fit_transform(X_scaled)
        
        # 确定保留的成分数
        cumsum_ratio = np.cumsum(pca.explained_variance_ratio_)
        n_components = np.argmax(cumsum_ratio >= self.config.pca_variance_ratio) + 1
        
        # 确保至少保留3个成分，最多不超过特征数的一半
        n_components = max(3, min(n_components, X.shape[1] // 2, X.shape[0] - 1))
        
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
    """集成模型 - 改进版"""
    
    def __init__(self, config: Config):
        self.config = config
        self.models = {}
        self.ensemble_weights = None
        
    def train_base_models(self, X: pd.DataFrame, y: pd.Series) -> Dict:
        """训练基础模型"""
        print("训练基础模型...")
        
        results = {}
        
        # 数据清理
        X_clean = X.replace([np.inf, -np.inf], np.nan)
        X_clean = X_clean.fillna(0)
        y_clean = y.replace([np.inf, -np.inf], np.nan)
        y_clean = y_clean.fillna(y.mean())
        
        # 1. Elastic Net
        print("训练 Elastic Net...")
        try:
            elastic_net = ElasticNet(**self.config.model_params['elastic_net'])
            elastic_net.fit(X_clean, y_clean)
            self.models['elastic_net'] = elastic_net
        except Exception as e:
            print(f"Elastic Net训练失败: {e}")
            # 使用简单线性回归作为备选
            from sklearn.linear_model import LinearRegression
            self.models['elastic_net'] = LinearRegression().fit(X_clean, y_clean)
        
        # 2. XGBoost
        print("训练 XGBoost...")
        try:
            xgb_model = xgb.XGBRegressor(**self.config.model_params['xgboost'])
            xgb_model.fit(X_clean, y_clean)
            self.models['xgboost'] = xgb_model
        except Exception as e:
            print(f"XGBoost训练失败: {e}")
            # 使用随机森林作为备选
            self.models['xgboost'] = RandomForestRegressor(n_estimators=50, random_state=42).fit(X_clean, y_clean)
        
        # 3. Random Forest
        print("训练 Random Forest...")
        try:
            rf_model = RandomForestRegressor(**self.config.model_params['random_forest'])
            rf_model.fit(X_clean, y_clean)
            self.models['random_forest'] = rf_model
        except Exception as e:
            print(f"Random Forest训练失败: {e}")
            # 使用简单回归作为备选
            from sklearn.linear_model import LinearRegression
            self.models['random_forest'] = LinearRegression().fit(X_clean, y_clean)
        
        # 交叉验证评估 - 改进版
        cv_results = {}
        
        # 使用K-fold而不是Leave-One-Out来避免nan问题
        n_samples = len(X_clean)
        k_folds = min(5, max(3, n_samples // 3))  # 动态确定折数
        kfold = KFold(n_splits=k_folds, shuffle=True, random_state=42)
        
        for name, model in self.models.items():
            try:
                cv_scores = cross_val_score(model, X_clean, y_clean, cv=kfold, scoring='r2')
                cv_results[name] = {
                    'cv_r2_mean': cv_scores.mean(),
                    'cv_r2_std': cv_scores.std(),
                    'cv_scores': cv_scores
                }
                print(f"{name} CV R²: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
            except Exception as e:
                print(f"{name} 交叉验证失败: {e}")
                cv_results[name] = {
                    'cv_r2_mean': 0.0,
                    'cv_r2_std': 0.0,
                    'cv_scores': np.array([0.0])
                }
        
        results['cv_results'] = cv_results
        
        # 计算集成权重
        self._calculate_ensemble_weights(X_clean, y_clean)
        
        return results
    
    def _calculate_ensemble_weights(self, X: pd.DataFrame, y: pd.Series):
        """计算集成权重"""
        print("计算集成权重...")
        
        try:
            # 获取各模型的预测
            predictions = {}
            for name, model in self.models.items():
                try:
                    pred = model.predict(X)
                    # 检查预测结果
                    if not (np.isnan(pred).any() or np.isinf(pred).any()):
                        predictions[name] = pred
                    else:
                        print(f"模型 {name} 预测结果包含异常值")
                        predictions[name] = np.full(len(X), y.mean())
                except Exception as e:
                    print(f"模型 {name} 预测失败: {e}")
                    predictions[name] = np.full(len(X), y.mean())
            
            # 计算基于性能的权重
            weights = {}
            total_performance = 0
            
            for name, pred in predictions.items():
                try:
                    # 计算R²作为性能指标
                    r2 = r2_score(y, pred)
                    performance = max(0, r2)  # 确保非负
                    weights[name] = performance
                    total_performance += performance
                except:
                    weights[name] = 0.1  # 默认小权重
                    total_performance += 0.1
            
            # 归一化权重
            if total_performance > 0:
                self.ensemble_weights = {name: w / total_performance for name, w in weights.items()}
            else:
                # 如果所有模型性能都很差，使用均等权重
                self.ensemble_weights = {name: 1/len(self.models) for name in self.models.keys()}
            
        except Exception as e:
            print(f"权重计算失败: {e}, 使用均等权重")
            self.ensemble_weights = {name: 1/len(self.models) for name in self.models.keys()}
        
        print(f"集成权重: {self.ensemble_weights}")
    
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """集成预测"""
        X_clean = X.replace([np.inf, -np.inf], np.nan)
        X_clean = X_clean.fillna(0)
        
        predictions = []
        
        for name, model in self.models.items():
            try:
                pred = model.predict(X_clean)
                weight = self.ensemble_weights[name]
                predictions.append(weight * pred)
            except Exception as e:
                print(f"模型 {name} 预测失败: {e}")
                # 使用平均值作为备选预测
                predictions.append(np.full(len(X_clean), 0.0))
        
        if predictions:
            return np.sum(predictions, axis=0)
        else:
            return np.zeros(len(X_clean))
    
    def get_feature_importance(self, feature_names: List[str]) -> pd.DataFrame:
        """获取特征重要性"""
        importance_df = pd.DataFrame(index=feature_names)
        
        # XGBoost特征重要性
        if 'xgboost' in self.models:
            try:
                if hasattr(self.models['xgboost'], 'feature_importances_'):
                    importance_df['xgboost_importance'] = self.models['xgboost'].feature_importances_
                else:
                    importance_df['xgboost_importance'] = [1/len(feature_names)] * len(feature_names)
            except:
                importance_df['xgboost_importance'] = [1/len(feature_names)] * len(feature_names)
        
        # Random Forest特征重要性
        if 'random_forest' in self.models:
            try:
                if hasattr(self.models['random_forest'], 'feature_importances_'):
                    importance_df['rf_importance'] = self.models['random_forest'].feature_importances_
                else:
                    importance_df['rf_importance'] = [1/len(feature_names)] * len(feature_names)
            except:
                importance_df['rf_importance'] = [1/len(feature_names)] * len(feature_names)
        
        # Elastic Net系数
        if 'elastic_net' in self.models:
            try:
                if hasattr(self.models['elastic_net'], 'coef_'):
                    importance_df['elastic_net_coef'] = np.abs(self.models['elastic_net'].coef_)
                else:
                    importance_df['elastic_net_coef'] = [1/len(feature_names)] * len(feature_names)
            except:
                importance_df['elastic_net_coef'] = [1/len(feature_names)] * len(feature_names)
        
        # 综合重要性（加权平均）
        if len(importance_df.columns) > 0:
            importance_df['ensemble_importance'] = importance_df.mean(axis=1)
            importance_df = importance_df.sort_values('ensemble_importance', ascending=False)
        
        return importance_df

class ModelEvaluator:
    """模型评估器 - 改进版"""
    
    def __init__(self, config: Config):
        self.config = config
        
    def comprehensive_evaluation(self, model: EnsembleModel, X: pd.DataFrame, y: pd.Series, 
                                sample_names: List[str]) -> Dict:
        """综合模型评估"""
        print("进行综合模型评估...")
        
        results = {}
        
        # 数据清理
        X_clean = X.replace([np.inf, -np.inf], np.nan)
        X_clean = X_clean.fillna(0)
        y_clean = y.replace([np.inf, -np.inf], np.nan)
        y_clean = y_clean.fillna(y.mean())
        
        # 1. 基础指标
        try:
            y_pred = model.predict(X_clean)
            
            # 检查预测结果
            if np.isnan(y_pred).any() or np.isinf(y_pred).any():
                print("警告: 预测结果包含异常值，进行修正")
                y_pred = np.nan_to_num(y_pred, nan=y_clean.mean(), posinf=y_clean.max(), neginf=y_clean.min())
            
            results['metrics'] = {
                'r2_score': r2_score(y_clean, y_pred),
                'rmse': np.sqrt(mean_squared_error(y_clean, y_pred)),
                'mae': mean_absolute_error(y_clean, y_pred),
                'mape': np.mean(np.abs((y_clean - y_pred) / (y_clean + 1e-8))) * 100  # 避免除零
            }
            
            print(f"R² Score: {results['metrics']['r2_score']:.4f}")
            print(f"RMSE: {results['metrics']['rmse']:.4f}")
            print(f"MAE: {results['metrics']['mae']:.4f}")
            print(f"MAPE: {results['metrics']['mape']:.2f}%")
            
        except Exception as e:
            print(f"评估指标计算失败: {e}")
            results['metrics'] = {
                'r2_score': 0.0,
                'rmse': 1.0,
                'mae': 1.0,
                'mape': 100.0
            }
            y_pred = np.full(len(y_clean), y_clean.mean())
        
        # 2. 残差分析
        residuals = y_clean - y_pred
        results['residuals'] = {
            'residuals': residuals,
            'residuals_mean': residuals.mean(),
            'residuals_std': residuals.std(),
            'sample_names': sample_names,
            'y_true': y_clean,
            'y_pred': y_pred
        }
        
        # 3. SHAP分析（如果模型支持）
        if hasattr(model.models.get('xgboost'), 'predict'):
            try:
                explainer = shap.TreeExplainer(model.models['xgboost'])
                shap_values = explainer.shap_values(X_clean)
                
                results['shap_analysis'] = {
                    'shap_values': shap_values,
                    'feature_names': X_clean.columns.tolist(),
                    'base_value': explainer.expected_value
                }
                print("SHAP分析完成")
            except Exception as e:
                print(f"SHAP分析失败: {e}")
                results['shap_analysis'] = None
        
        return results

class Visualizer:
    """可视化器 - 改进版"""
    
    def __init__(self, config: Config):
        self.config = config
        self.output_dir = Path(config.output_dir)
        self.output_dir.mkdir(exist_ok=True)
        
    def plot_feature_selection_results(self, selection_results: Dict, save: bool = True):
        """可视化特征选择结果"""
        try:
            fig, axes = plt.subplots(2, 2, figsize=(16, 12))
            fig.suptitle('特征选择结果分析', fontsize=16, fontweight='bold')
            
            # 1. Lasso系数
            ax1 = axes[0, 0]
            lasso_coefs = selection_results.get('lasso_coefficients', {})
            non_zero_coefs = {k: v for k, v in lasso_coefs.items() if abs(v) > 1e-6}
            
            if non_zero_coefs:
                features = list(non_zero_coefs.keys())[:15]  # 限制显示数量
                coefficients = [non_zero_coefs[f] for f in features]
                
                bars = ax1.barh(range(len(features)), coefficients, alpha=0.7)
                ax1.set_yticks(range(len(features)))
                ax1.set_yticklabels(features, fontsize=8)
                ax1.set_xlabel('Lasso系数')
                ax1.set_title(f'Lasso特征选择 (显示前15个)')
                ax1.grid(True, alpha=0.3)
                
                # 颜色编码
                colors = ['red' if c < 0 else 'blue' for c in coefficients]
                for bar, color in zip(bars, colors):
                    bar.set_color(color)
            else:
                ax1.text(0.5, 0.5, '无有效Lasso特征', ha='center', va='center', transform=ax1.transAxes)
            
            # 2. RFE排名
            ax2 = axes[0, 1]
            rfe_ranking = selection_results.get('rfe_ranking', {})
            selected_features = [k for k, v in rfe_ranking.items() if v == 1]
            
            if selected_features:
                selected_features = selected_features[:15]  # 限制显示数量
                ax2.barh(range(len(selected_features)), [1] * len(selected_features), alpha=0.7, color='green')
                ax2.set_yticks(range(len(selected_features)))
                ax2.set_yticklabels(selected_features, fontsize=8)
                ax2.set_xlabel('选择状态')
                ax2.set_title(f'RFE特征选择 (显示前15个)')
                ax2.grid(True, alpha=0.3)
            else:
                ax2.text(0.5, 0.5, '无有效RFE特征', ha='center', va='center', transform=ax2.transAxes)
            
            # 3. 统计方法评分
            ax3 = axes[1, 0]
            stat_scores = selection_results.get('statistical_scores', {})
            final_features = selection_results.get('final_features', [])
            
            final_scores = {k: v for k, v in stat_scores.items() if k in final_features}
            
            if final_scores:
                features = list(final_scores.keys())[:15]
                scores = [final_scores[f] for f in features]
                
                ax3.barh(range(len(features)), scores, alpha=0.7, color='orange')
                ax3.set_yticks(range(len(features)))
                ax3.set_yticklabels(features, fontsize=8)
                ax3.set_xlabel('F统计量')
                ax3.set_title('统计方法特征评分')
                ax3.grid(True, alpha=0.3)
            else:
                ax3.text(0.5, 0.5, '无有效统计特征', ha='center', va='center', transform=ax3.transAxes)
            
            # 4. 最终特征重要性对比
            ax4 = axes[1, 1]
            importance_summary = selection_results.get('feature_importance_summary', {})
            correlations = importance_summary.get('correlations', {})
            
            if correlations:
                features = list(correlations.keys())[:15]
                corr_values = [abs(correlations[f]['correlation']) for f in features]
                
                bars = ax4.barh(range(len(features)), corr_values, alpha=0.7, color='purple')
                ax4.set_yticks(range(len(features)))
                ax4.set_yticklabels(features, fontsize=8)
                ax4.set_xlabel('与目标的相关性 (绝对值)')
                ax4.set_title('最终特征与跳远成绩的相关性')
                ax4.grid(True, alpha=0.3)
            else:
                ax4.text(0.5, 0.5, '无相关性数据', ha='center', va='center', transform=ax4.transAxes)
            
            plt.tight_layout()
            
            if save:
                plt.savefig(self.output_dir / '特征选择结果.png', dpi=300, bbox_inches='tight')
                print(f"特征选择结果图已保存")
            
            plt.show()
            
        except Exception as e:
            print(f"特征选择结果可视化失败: {e}")
    
    def plot_pca_results(self, pca_results: Dict, save: bool = True):
        """可视化PCA结果"""
        try:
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
            loadings = pca_results['feature_loadings'].iloc[:, :min(2, n_components)]
            
            if loadings.shape[1] > 0:
                im = ax3.imshow(loadings.T, cmap='RdBu_r', aspect='auto')
                ax3.set_xticks(range(len(loadings.index)))
                ax3.set_xticklabels(loadings.index, rotation=45, ha='right', fontsize=8)
                ax3.set_yticks(range(len(loadings.columns)))
                ax3.set_yticklabels(loadings.columns)
                ax3.set_title('主成分的特征载荷')
                plt.colorbar(im, ax=ax3)
            else:
                ax3.text(0.5, 0.5, '无载荷数据', ha='center', va='center', transform=ax3.transAxes)
            
            # 4. 主成分贡献饼图
            ax4 = axes[1, 1]
            top_components = min(5, len(pca_results['explained_variance_ratio']))
            top_variance = pca_results['explained_variance_ratio'][:top_components]
            remaining = max(0, 1 - sum(top_variance))
            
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
            
        except Exception as e:
            print(f"PCA结果可视化失败: {e}")
    
    def plot_model_performance(self, evaluation_results: Dict, save: bool = True):
        """可视化模型性能"""
        try:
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
            
            ax2.hist(residuals, bins=min(10, len(residuals)//2), alpha=0.7, color='green', edgecolor='black')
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
            
        except Exception as e:
            print(f"模型性能可视化失败: {e}")
    
    def plot_feature_importance(self, importance_df: pd.DataFrame, save: bool = True):
        """可视化特征重要性"""
        try:
            fig, axes = plt.subplots(2, 2, figsize=(16, 12))
            fig.suptitle('特征重要性分析', fontsize=16, fontweight='bold')
            
            # 1. 综合特征重要性
            ax1 = axes[0, 0]
            top_features = importance_df.head(15)
            
            if not top_features.empty:
                bars = ax1.barh(range(len(top_features)), top_features['ensemble_importance'], alpha=0.7, color='skyblue')
                ax1.set_yticks(range(len(top_features)))
                ax1.set_yticklabels(top_features.index, fontsize=8)
                ax1.set_xlabel('综合重要性')
                ax1.set_title('综合特征重要性排序 (Top 15)')
                ax1.grid(True, alpha=0.3)
            else:
                ax1.text(0.5, 0.5, '无重要性数据', ha='center', va='center', transform=ax1.transAxes)
            
            # 2. XGBoost特征重要性
            if 'xgboost_importance' in importance_df.columns:
                ax2 = axes[0, 1]
                xgb_top = importance_df.nlargest(15, 'xgboost_importance')
                
                if not xgb_top.empty:
                    ax2.barh(range(len(xgb_top)), xgb_top['xgboost_importance'], alpha=0.7, color='orange')
                    ax2.set_yticks(range(len(xgb_top)))
                    ax2.set_yticklabels(xgb_top.index, fontsize=8)
                    ax2.set_xlabel('XGBoost重要性')
                    ax2.set_title('XGBoost特征重要性 (Top 15)')
                    ax2.grid(True, alpha=0.3)
                else:
                    ax2.text(0.5, 0.5, '无XGBoost数据', ha='center', va='center', transform=ax2.transAxes)
            
            # 3. Elastic Net系数
            if 'elastic_net_coef' in importance_df.columns:
                ax3 = axes[1, 0]
                elastic_top = importance_df.nlargest(15, 'elastic_net_coef')
                
                if not elastic_top.empty:
                    bars = ax3.barh(range(len(elastic_top)), elastic_top['elastic_net_coef'], alpha=0.7)
                    ax3.set_yticks(range(len(elastic_top)))
                    ax3.set_yticklabels(elastic_top.index, fontsize=8)
                    ax3.set_xlabel('|Elastic Net系数|')
                    ax3.set_title('Elastic Net特征系数 (Top 15)')
                    ax3.grid(True, alpha=0.3)
                else:
                    ax3.text(0.5, 0.5, '无Elastic Net数据', ha='center', va='center', transform=ax3.transAxes)
            
            # 4. 不同方法的重要性对比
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
            else:
                ax4.text(0.5, 0.5, '无对比数据', ha='center', va='center', transform=ax4.transAxes)
            
            plt.tight_layout()
            
            if save:
                plt.savefig(self.output_dir / '特征重要性分析.png', dpi=300, bbox_inches='tight')
                print(f"特征重要性分析图已保存")
            
            plt.show()
            
        except Exception as e:
            print(f"特征重要性可视化失败: {e}")
    
    def plot_shap_analysis(self, shap_data: Dict, save: bool = True):
        """可视化SHAP分析结果"""
        if shap_data is None:
            print("没有SHAP分析数据，跳过可视化")
            return
        
        try:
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
            
        except Exception as e:
            print(f"SHAP分析可视化失败: {e}")

class LongJumpPerformanceAnalyzer:
    """立定跳远成绩分析主类 - 完全改进版"""
    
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
        
        # **新增：保存原始特征矩阵**
        self.save_training_dataset(X, y, sample_names, stage="original")
        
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
        
        # **新增：保存特征选择后的数据**
        self.save_training_dataset(X_selected, y, sample_names, 
                                selected_features=selected_features, stage="selected")
        
        self.results['feature_selection'] = selection_results
        self.visualizer.plot_feature_selection_results(selection_results)
        
        # 3. 主成分分析
        print("\n【步骤3】主成分分析降维...")
        X_pca, pca_results = self.dimensionality_reducer.apply_pca(X_selected)
        
        # **新增：保存PCA后的数据**
        self.save_training_dataset(X_pca, y, sample_names, 
                                selected_features=selected_features, stage="pca")
        
        self.results['pca_analysis'] = pca_results
        self.visualizer.plot_pca_results(pca_results)
        
        # 选择是否使用PCA结果
        use_pca = True
        X_final = X_pca if use_pca else X_selected
        
        # **新增：保存最终训练数据**
        final_stage = "final_pca" if use_pca else "final_selected"
        self.save_training_dataset(X_final, y, sample_names, 
                                selected_features=selected_features, stage=final_stage)
        
        print(f"最终特征矩阵: {X_final.shape}")
        
        # 3. 主成分分析
        print("\n【步骤3】主成分分析降维...")
        X_pca, pca_results = self.dimensionality_reducer.apply_pca(X_selected)
        
        self.results['pca_analysis'] = pca_results
        self.visualizer.plot_pca_results(pca_results)
        
        # 选择是否使用PCA结果
        use_pca = True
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
                cv_mean = cv_data['cv_r2_mean']
                cv_std = cv_data['cv_r2_std']
                if not (np.isnan(cv_mean) or np.isnan(cv_std)):
                    report.append(f"- {model_name}: R² = {cv_mean:.4f} ± {cv_std:.4f}")
                else:
                    report.append(f"- {model_name}: R² = 数据不足")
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
        """保存分析结果 - 修复JSON序列化问题"""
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
        
        # 保存结果摘要 - 修复序列化问题
        def convert_to_serializable(obj):
            """转换为JSON可序列化的类型"""
            if isinstance(obj, dict):
                return {k: convert_to_serializable(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [convert_to_serializable(item) for item in obj]
            elif isinstance(obj, (np.integer, np.int64)):
                return int(obj)
            elif isinstance(obj, (np.floating, np.float64)):
                return float(obj)
            elif isinstance(obj, np.ndarray):
                return obj.tolist()
            elif pd.isna(obj):
                return None
            else:
                return obj
        
        try:
            results_summary = {
                'model_performance': self.results.get('model_evaluation', {}).get('metrics', {}),
                'selected_features': self.results.get('feature_selection', {}).get('final_features', []),
                'pca_components': self.results.get('pca_analysis', {}).get('n_components', 0)
            }
            
            # 转换为可序列化格式
            results_summary = convert_to_serializable(results_summary)
            
            summary_path = self.visualizer.output_dir / "results_summary.json"
            with open(summary_path, 'w', encoding='utf-8') as f:
                json.dump(results_summary, f, ensure_ascii=False, indent=2)
            print(f"结果摘要已保存至: {summary_path}")
            
        except Exception as e:
            print(f"结果摘要保存失败: {e}")

            print("\n训练数据集文件说明:")

        print("- training_dataset_original.csv: 原始特征矩阵")
        print("- training_dataset_selected.csv: 特征选择后的数据")
        print("- training_dataset_pca.csv: PCA降维后的数据")
        print("- training_dataset_final_*.csv: 最终训练数据")
        print("- feature_descriptions_*.csv: 各阶段特征统计描述")
        print("- sample_statistics_*.txt: 各阶段样本统计信息")
        print("- data_dictionary_*.json: 数据字典和元信息")

    def save_training_dataset(self, X: pd.DataFrame, y: pd.Series, sample_names: List[str], 
                         selected_features: List[str] = None, stage: str = "final"):
        """保存训练数据集供人工检查
        
        Args:
            X: 特征矩阵
            y: 目标变量
            sample_names: 样本名称列表
            selected_features: 选择的特征列表
            stage: 保存阶段标识 ("original", "selected", "pca", "final")
        """
        print(f"保存{stage}阶段训练数据集...")
        
        # 创建带阶段标识的文件名
        stage_suffix = f"_{stage}" if stage != "final" else ""
        
        # 1. 保存完整训练数据集
        dataset_path = self.visualizer.output_dir / f"training_dataset{stage_suffix}.csv"
        training_data = X.copy()
        training_data['target_score'] = y.values
        training_data['sample_id'] = sample_names
        
        # 添加样本元信息
        training_data['athlete_name'] = [name.split('_')[0] for name in sample_names]
        training_data['condition'] = [name.split('_')[1] for name in sample_names]
        training_data['test_number'] = [name.split('_')[2] for name in sample_names]
        
        # 重新排列列顺序，把元信息放前面
        meta_cols = ['sample_id', 'athlete_name', 'condition', 'test_number', 'target_score']
        feature_cols = [col for col in training_data.columns if col not in meta_cols]
        training_data = training_data[meta_cols + feature_cols]
        
        training_data.to_csv(dataset_path, encoding='utf-8', index=False)
        
        # 2. 保存特征描述统计
        feature_desc_path = self.visualizer.output_dir / f"feature_descriptions{stage_suffix}.csv"
        feature_stats = pd.DataFrame({
            'feature_name': X.columns,
            'data_type': [str(X[col].dtype) for col in X.columns],
            'mean': X.mean(),
            'std': X.std(),
            'min': X.min(),
            'max': X.max(),
            'median': X.median(),
            'missing_count': X.isnull().sum(),
            'missing_rate': X.isnull().sum() / len(X) * 100,
            'unique_count': X.nunique(),
            'zero_count': (X == 0).sum()
        }).round(4)
        
        # 添加特征分类
        def categorize_feature(feature_name):
            if any(keyword in feature_name.lower() for keyword in ['angle', 'ankle', 'knee', 'hip', 'arm']):
                return '角度特征'
            elif any(keyword in feature_name.lower() for keyword in ['velocity', 'acceleration', 'distance']):
                return '运动学特征'
            elif any(keyword in feature_name.lower() for keyword in ['gesture', 'hand', 'leg', 'trunk']):
                return '姿势特征'
            elif any(keyword in feature_name.lower() for keyword in ['age', 'height', 'weight', 'bmi', 'muscle']):
                return '体质特征'
            elif 'pc' in feature_name.lower():
                return '主成分特征'
            else:
                return '其他特征'
        
        feature_stats['feature_category'] = [categorize_feature(name) for name in X.columns]
        feature_stats.to_csv(feature_desc_path, encoding='utf-8', index=False)
        
        # 3. 保存详细样本统计
        sample_stats_path = self.visualizer.output_dir / f"sample_statistics{stage_suffix}.txt"
        with open(sample_stats_path, 'w', encoding='utf-8') as f:
            f.write(f"训练集统计信息 ({stage}阶段)\n")
            f.write("=" * 50 + "\n\n")
            
            # 基础统计
            f.write("1. 基础统计\n")
            f.write(f"   样本数量: {len(X)}\n")
            f.write(f"   特征数量: {X.shape[1]}\n")
            f.write(f"   成绩范围: {y.min():.2f} - {y.max():.2f} 米\n")
            f.write(f"   成绩均值: {y.mean():.2f} ± {y.std():.2f} 米\n")
            f.write(f"   成绩中位数: {y.median():.2f} 米\n\n")
            
            # 按运动者分组统计
            f.write("2. 样本分布\n")
            athlete_stats = {}
            condition_stats = {'调整前': 0, '调整后': 0}
            
            for sample_id in sample_names:
                parts = sample_id.split('_')
                athlete = parts[0]
                condition = parts[1]
                
                if athlete not in athlete_stats:
                    athlete_stats[athlete] = {'调整前': 0, '调整后': 0, 'scores': []}
                
                athlete_stats[athlete][condition] += 1
                condition_stats[condition] += 1
                
                # 获取对应的成绩
                idx = sample_names.index(sample_id)
                athlete_stats[athlete]['scores'].append(y.iloc[idx])
            
            f.write(f"   调整前样本: {condition_stats['调整前']} 个\n")
            f.write(f"   调整后样本: {condition_stats['调整后']} 个\n\n")
            
            f.write("3. 各运动者详细信息\n")
            for athlete, stats in sorted(athlete_stats.items()):
                f.write(f"   {athlete}:\n")
                f.write(f"     调整前: {stats['调整前']} 个样本\n")
                f.write(f"     调整后: {stats['调整后']} 个样本\n")
                if stats['scores']:
                    scores = stats['scores']
                    f.write(f"     成绩范围: {min(scores):.2f} - {max(scores):.2f} 米\n")
                    f.write(f"     成绩均值: {np.mean(scores):.2f} ± {np.std(scores):.2f} 米\n")
                f.write("\n")
            
            # 特征分类统计
            f.write("4. 特征分类统计\n")
            feature_categories = feature_stats['feature_category'].value_counts()
            for category, count in feature_categories.items():
                f.write(f"   {category}: {count} 个特征\n")
            f.write("\n")
            
            # 如果有选择的特征信息
            if selected_features:
                f.write("5. 特征选择信息\n")
                f.write(f"   原始特征数: {len(selected_features) if stage == 'selected' else 'N/A'}\n")
                f.write(f"   当前特征数: {len(X.columns)}\n")
                if stage == 'selected':
                    f.write("   选择的关键特征:\n")
                    for i, feature in enumerate(selected_features[:10], 1):
                        f.write(f"     {i}. {feature}\n")
        
        # 4. 保存相关性矩阵（如果特征数不太多）
        if len(X.columns) <= 50:  # 只对特征数较少的情况计算相关性
            corr_path = self.visualizer.output_dir / f"feature_correlation{stage_suffix}.csv"
            correlation_matrix = X.corr()
            correlation_matrix.to_csv(corr_path, encoding='utf-8')
            print(f"特征相关性矩阵已保存至: {corr_path}")
        
        # 5. 创建数据字典
        data_dict_path = self.visualizer.output_dir / f"data_dictionary{stage_suffix}.json"
        data_dictionary = {
            'dataset_info': {
                'stage': stage,
                'samples_count': len(X),
                'features_count': X.shape[1],
                'creation_time': pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')
            },
            'target_variable': {
                'name': 'target_score',
                'description': '立定跳远成绩（米）',
                'min': float(y.min()),
                'max': float(y.max()),
                'mean': float(y.mean()),
                'std': float(y.std())
            },
            'features': {
                col: {
                    'category': categorize_feature(col),
                    'description': self._get_feature_description(col),
                    'missing_rate': float(X[col].isnull().sum() / len(X) * 100)
                } for col in X.columns
            },
            'sample_distribution': dict(condition_stats)
        }
        
        with open(data_dict_path, 'w', encoding='utf-8') as f:
            json.dump(data_dictionary, f, ensure_ascii=False, indent=2)
        
        print(f"训练数据集已保存至: {dataset_path}")
        print(f"特征描述已保存至: {feature_desc_path}")
        print(f"样本统计已保存至: {sample_stats_path}")
        print(f"数据字典已保存至: {data_dict_path}")

    def _get_feature_description(self, feature_name: str) -> str:
        """获取特征描述"""
        descriptions = {
            # 角度特征
            'ankle_angle': '踝关节角度',
            'knee_angle': '膝关节角度', 
            'hip_angle': '髋关节角度',
            'arm_angle': '臂关节角度',
            'takeoff_angle': '起跳角度',
            'forward_angle': '前屈角度',
            'extend_angle': '前伸角度',
            'landing_angle': '落地角度',
            
            # 运动学特征
            'max_velocity': '最大速度',
            'avg_velocity': '平均速度',
            'max_acceleration': '最大加速度',
            'total_distance': '总运动距离',
            'horizontal_distance': '水平位移',
            'trajectory_efficiency': '轨迹效率',
            
            # 姿势特征
            'hand_gesture': '手部动作幅度',
            'leg_gesture': '腿部动作幅度',
            'trunk_gesture': '躯干动作幅度',
            
            # 体质特征
            'age': '年龄',
            'height': '身高',
            'weight': '体重',
            'bmi': '身体质量指数',
            'muscle_rate': '肌肉率',
            'explosive_index': '爆发力指数',
            
            # 条件特征
            'is_after_adjustment': '是否为调整后数据'
        }
        
        # 处理带帧号的特征
        for base_name, desc in descriptions.items():
            if feature_name.startswith(base_name):
                if '_frame_' in feature_name:
                    frame_num = feature_name.split('_frame_')[-1]
                    frame_desc = {'0': '起跳时刻', '1': '空中时刻', '2': '落地时刻'}.get(frame_num, f'第{frame_num}帧')
                    return f"{desc}({frame_desc})"
                return desc
        
        # 主成分特征
        if feature_name.startswith('PC'):
            return f"第{feature_name[2:]}主成分"
        
        return feature_name  # 默认返回特征名本身

# 主函数
def main():
    """主函数 - 完整的分析流程"""
    
    # 创建分析器
    analyzer = LongJumpPerformanceAnalyzer()
    
    try:
        # 1. 加载数据
        samples = analyzer.load_all_data(
            pose_data_dir="E:\比赛\数学建模(2025)\比赛\E题\excel_data\附件3",
            physique_file="E:\比赛\数学建模(2025)\比赛\E题\附件\附件4.xlsx",
            before_scores_file="E:\比赛\数学建模(2025)\比赛\E题\附件\附件3\姿势调整前\运动者姿势调整前的跳远成绩.txt",
            after_scores_file="E:\比赛\数学建模(2025)\比赛\E题\附件\附件3\姿势调整后\运动者姿势调整后的跳远成绩.txt"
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
        import traceback
        traceback.print_exc()
        return None

if __name__ == "__main__":
    analyzer = main()
