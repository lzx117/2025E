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
    output_dir: str = "results_3"
    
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
                "pose_data_dir": "E:\比赛\数学建模(2025)\比赛\E题\excel_data\附件5",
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
    
class DataPreprocessingPipeline:
    """数据预处理流水线"""
    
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
        
        # 存储数据和结果
        self.samples = []
        self.X = pd.DataFrame()
        self.y = pd.Series()
        self.feature_names = []
        self.processed_data = {}
    
    def load_data(self):
        """加载所有数据"""
        print("="*60)
        print("              开始加载数据")
        print("="*60)
        
        self.samples = self.data_loader.load_all_data(
            self.config.data_paths["pose_data_dir"],
            self.config.data_paths["physique_file"],
            self.config.data_paths["before_scores_file"],
            self.config.data_paths["after_scores_file"]
        )
        
        if not self.samples:
            raise ValueError("数据加载失败，未找到有效样本")
        
        print(f"成功加载 {len(self.samples)} 个样本")
        return self.samples
    
    def extract_features(self):
        """提取特征"""
        print("\n" + "="*60)
        print("              开始特征提取")
        print("="*60)
        
        if not self.samples:
            raise ValueError("请先加载数据")
        
        self.X, self.y, sample_names = self.feature_engineering.build_feature_matrix(self.samples)
        
        if self.X.empty or len(self.y) == 0:
            raise ValueError("特征提取失败，特征矩阵为空")
        
        self.feature_names = self.X.columns.tolist()
        print(f"特征提取完成: {self.X.shape}")
        
        # 保存原始特征信息
        self.processed_data['original_features'] = {
            'X': self.X,
            'y': self.y,
            'feature_names': self.feature_names,
            'sample_names': sample_names
        }
        
        return self.X, self.y
    
    def select_features(self):
        """特征选择"""
        print("\n" + "="*60)
        print("              开始特征选择")
        print("="*60)
        
        if self.X.empty:
            raise ValueError("请先提取特征")
        
        X_selected, selected_features, selection_results = self.feature_selector.select_features(self.X, self.y)
        
        # 更新当前特征矩阵
        self.X = X_selected
        self.feature_names = selected_features
        
        print(f"特征选择完成: {self.X.shape}")
        
        # 保存特征选择结果
        self.processed_data['feature_selection'] = {
            'X': self.X,
            'selected_features': selected_features,
            'selection_results': selection_results
        }
        
        return self.X, selected_features
    
    def reduce_dimensions(self):
        """降维处理"""
        print("\n" + "="*60)
        print("开始降维处理")
        print("="*60)
        
        if self.X.empty:
            raise ValueError("请先进行特征选择")
        
        X_pca, pca_results = self.dimensionality_reducer.apply_pca(self.X)
        
        # 更新当前特征矩阵
        self.X = X_pca
        
        print(f"降维完成: {self.X.shape}")
        
        # 保存降维结果
        self.processed_data['dimensionality_reduction'] = {
            'X': self.X,
            'pca_results': pca_results
        }
        
        return self.X
    
    def run_pipeline(self):
        """运行完整的数据预处理流水线"""
        self.load_data()
        self.extract_features()
        self.select_features()
        self.reduce_dimensions()
        
        print("\n" + "="*60)
        print("数据预处理流水线完成！")
        print("="*60)
        print(f"最终特征矩阵维度: {self.X.shape}")
        
        # 返回最终处理后的数据和中间结果
        return {
            'X': self.X,
            'y': self.y,
            'processed_data': self.processed_data,
            'config': self.config
        }
    
    def save_processed_data(self, output_dir: str = None):
        """保存处理后的数据"""
        if not output_dir:
            output_dir = self.config.output_dir
        
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # 保存最终特征矩阵
        final_data = pd.concat([self.y, self.X], axis=1)
        final_data.to_csv(output_path / "processed_data.csv", index=False)
        
        # 保存特征名称
        with open(output_path / "feature_names.txt", 'w') as f:
            f.write("\n".join(self.feature_names))
        
        # 保存配置
        config_path = output_path / "config.yaml"
        with open(config_path, 'w', encoding='utf-8') as f:
            yaml.dump(self.config.__dict__, f, default_flow_style=False, allow_unicode=True)
        
        print(f"处理后的数据已保存至: {output_path}")

# 使用示例
if __name__ == "__main__":
    # 初始化流水线
    pipeline = DataPreprocessingPipeline()
    
    # 运行完整流水线
    results = pipeline.run_pipeline()
    
    # 保存处理后的数据
    pipeline.save_processed_data()
    
    # 获取处理后的数据
    X_processed = results['X']
    y_target = results['y']
    print("预处理完成，可以用于模型训练")