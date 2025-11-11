import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import json
import yaml
import warnings
import re
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.feature_selection import RFE
from sklearn.linear_model import Lasso
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import cross_val_score, KFold
from sklearn.metrics import r2_score, mean_squared_error
import xgboost as xgb
from scipy.signal import savgol_filter
from scipy.interpolate import CubicSpline
from sklearn.cluster import KMeans
import joblib
from matplotlib import rcParams

# --- 基本设置 ---
warnings.filterwarnings('ignore')
rcParams['font.sans-serif'] = ['SimHei']
rcParams['axes.unicode_minus'] = False

# ==============================================================================
# 1. 基础类定义 (这些是管道内部需要的组件，与您之前的代码基本一致)
# ==============================================================================

@dataclass
class Config:
    """配置类，用于存储所有超参数和设置"""
    output_dir: str = "results_1"
    key_joints: List[int] = None
    biomech_features: List[str] = None
    model_params: Dict = None
    pca_variance_ratio: float = 0.85
    feature_selection_k: int = 15
    phase_detection: Dict = None
    
    def __post_init__(self):
        # 使用简化的默认值，因为这些主要在训练时定义
        if self.key_joints is None: self.key_joints = [0, 12, 14, 16, 24, 26, 28, 29, 30]
        if self.biomech_features is None: self.biomech_features = ['ankle_angle', 'knee_angle', 'hip_angle', 'arm_angle', 'takeoff_angle', 'forward_angle', 'extend_angle', 'landing_angle']
        if self.phase_detection is None: self.phase_detection = {'method': 'advanced', 'window_size': 7, 'polyorder': 2, 'initial_height_threshold': 10, 'velocity_threshold': 0.1, 'n_clusters': 5, 'frame_rate': 30}
        if self.model_params is None: self.model_params = {'xgboost': {'n_estimators': 100, 'max_depth': 3, 'learning_rate': 0.1, 'random_state': 42}, 'elastic_net': {'alpha': 0.1, 'l1_ratio': 0.5, 'random_state': 42}, 'random_forest': {'n_estimators': 100, 'max_depth': 5, 'random_state': 42}}

# (为了代码简洁，这里省略了 AdvancedPhaseDetector, BiomechanicsFeatureExtractor, 
#  PhysiqueFeatureExtractor 等辅助类的完整代码，它们和您提供的版本完全相同。
#  在实际运行时，请确保这些类已定义。)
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

class FeatureEngineeringForInference:
    def __init__(self, config):
        self.config = config
        self.biomech_extractor = BiomechanicsFeatureExtractor(config)
        self.physique_extractor = PhysiqueFeatureExtractor()
    def extract_all_features(self, pose_data, physique_data, name, takeoff, landing, is_after):
        pose_features = self.biomech_extractor.extract_all_pose_features(pose_data, takeoff, landing)
        physique_features = self.physique_extractor.extract_physique_features(physique_data, name)
        combined = {**pose_features, **physique_features}
        combined['is_after_adjustment'] = 1 if is_after else 0
        return {k: (v if pd.notna(v) and np.isfinite(v) else 0) for k, v in combined.items()}

# ==============================================================================
# 2. 核心封装类：LongJumpPredictor (这是新的、简化的核心！)
# ==============================================================================
class LongJumpPredictor:
    """
    一个完整的、封装了预处理和模型的立定跳远成绩预测器。
    训练后，只需保存和加载这个类的实例即可。
    """
    def __init__(self, model: object, config: Config, all_feature_names: List[str], 
                 selected_features: List[str], scaler: StandardScaler, pca_model: PCA):
        """
        初始化预测器。
        
        Args:
            model (object): 训练好的集成模型（例如 EnsembleModel 的实例）。
            config (Config): 训练时使用的 Config 实例。
            all_feature_names (List[str]): 训练时生成的所有原始特征的名称列表。
            selected_features (List[str]): 训练后被选择出的特征名称列表。
            scaler (StandardScaler): 在训练数据上 fit 好的 StandardScaler 对象。
            pca_model (PCA): 在训练数据上 fit 好的 PCA 对象。
        """
        self.model = model
        self.config = config
        self.all_feature_names = all_feature_names
        self.selected_features = selected_features
        self.scaler = scaler
        self.pca_model = pca_model
        
        # 内部组件初始化
        self.phase_detector = AdvancedPhaseDetector(self.config)
        self.feature_engineer = FeatureEngineeringForInference(self.config)
        
        print("✅ 立定跳远预测器初始化成功，随时可以进行预测。")

    def predict(self, pose_data: pd.DataFrame, physique_data: pd.DataFrame, 
                athlete_name: str, is_after_adjustment: bool = False) -> float:
        """
        对单一样本的原始数据进行完整的处理并返回预测成绩。

        Args:
            pose_data (pd.DataFrame): 单次跳远的原始姿态数据。
            physique_data (pd.DataFrame): 包含所有运动员的原始体质数据。
            athlete_name (str): 当前样本的运动员姓名。
            is_after_adjustment (bool): 指示样本是否为“姿势调整后”。

        Returns:
            float: 预测的立定跳远成绩（米）。
        """
        print(f"\n🚀 开始为 '{athlete_name}' 进行成绩预测...")
        
        # 步骤 1: 运动阶段检测
        print("   - 步骤 1/5: 检测运动阶段...")
        takeoff, landing = self.phase_detector.detect_phases(pose_data)
        if takeoff is None or landing is None or landing <= takeoff:
            raise ValueError("运动阶段检测失败，无法预测。")

        # 步骤 2: 提取全量特征
        print("   - 步骤 2/5: 提取所有相关特征...")
        feature_dict = self.feature_engineer.extract_all_features(
            pose_data, physique_data, athlete_name, takeoff, landing, is_after_adjustment
        )

        # 步骤 3: 构建与训练时结构一致的特征向量
        print("   - 步骤 3/5: 对齐特征向量...")
        X_full = pd.DataFrame(0, index=[0], columns=self.all_feature_names)
        for feature, value in feature_dict.items():
            if feature in X_full.columns:
                X_full.loc[0, feature] = value

        # 步骤 4: 特征选择 (使用存储的列表)
        print("   - 步骤 4/5: 选择关键特征...")
        X_selected = X_full[self.selected_features]
        
        # 步骤 5: 数据标准化与PCA降维 (使用存储的转换器)
        print("   - 步骤 5/5: 应用标准化和PCA转换...")
        X_scaled = self.scaler.transform(X_selected)
        X_pca = self.pca_model.transform(X_scaled)
        
        pca_columns = [f'PC{i+1}' for i in range(X_pca.shape[1])]
        X_final = pd.DataFrame(X_pca, columns=pca_columns)
        
        # 核心步骤: 模型预测
        predicted_score = self.model.predict(X_final)
        
        print(f"✅ 预测完成！")
        return predicted_score[0]

    def save(self, filepath: str):
        """将整个预测器对象保存到文件。"""
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, filepath)
        print(f"📦 预测器已成功保存至: {filepath}")

    @staticmethod
    def load(filepath: str) -> 'LongJumpPredictor':
        """从文件加载预测器对象。"""
        predictor = joblib.load(filepath)
        print(f"📂 预测器已从 {filepath} 加载。")
        return predictor

# ==============================================================================
# 3. 训练脚本主逻辑 (train_and_save_predictor.py)
#    - 运行这部分代码来训练模型并生成 predictor.pkl 文件。
# ==============================================================================
def run_training_pipeline():
    """
    完整的训练流程，最后打包并保存预测器。
    """
    print("\n" + "="*80)
    print("              开始执行：训练模型并保存一体化预测器")
    print("="*80)
    
    # --- 训练过程 (这里用简化的代码代替您原有的完整训练流程) ---
    print("\n[模拟训练流程] ...")
    
    # 假设这是您的 analyzer 经过完整训练后得到的结果
    # 在您的实际代码中，这些都来自于 analyzer 对象的属性
    config = Config()
    
    # 模拟数据加载和特征工程的结果
    print("1. [模拟] 加载数据和特征工程...")
    sample_features = ['ankle_angle_frame_0', 'knee_angle_frame_0', 'arm_angle_frame_0', 'max_velocity', 'avg_velocity', 'bmi', 'muscle_rate', 'explosive_index', 'is_after_adjustment', 'extra_feat_1', 'extra_feat_2']
    X_train = pd.DataFrame(np.random.rand(100, len(sample_features)), columns=sample_features)
    y_train = pd.Series(np.random.rand(100) * 2 + 1.5) # 成绩在1.5米到3.5米之间

    # 模拟特征选择
    print("2. [模拟] 特征选择...")
    # 假设最终选择了这些特征
    selected_features = ['max_velocity', 'explosive_index', 'bmi', 'knee_angle_frame_0', 'is_after_adjustment']
    X_selected = X_train[selected_features]

    # 模拟标准化和PCA
    print("3. [模拟] 标准化与PCA降维...")
    scaler = StandardScaler().fit(X_selected)
    X_scaled = scaler.transform(X_selected)
    
    pca_model = PCA(n_components=0.85).fit(X_scaled) # 保留85%方差
    X_pca = pca_model.transform(X_scaled)
    print(f"   -> PCA降维后特征数: {pca_model.n_components_}")

    # 模拟模型训练
    print("4. [模拟] 训练集成模型...")
    # 简单起见，我们只用一个XGBoost作为“集成模型”
    final_model = xgb.XGBRegressor(random_state=42).fit(X_pca, y_train)

    print("\n[训练流程结束] 所有组件已准备就绪。")
    # --- 模拟训练结束 ---

    # --- 核心步骤：打包并保存预测器 ---
    print("\n" + "-"*80)
    print("              打包并保存最终的预测器")
    print("-"*80)
    
    predictor = LongJumpPredictor(
        model=final_model,
        config=config,
        all_feature_names=X_train.columns.tolist(), # 训练前所有特征的列表
        selected_features=selected_features,        # 特征选择后的列表
        scaler=scaler,                              # 训练好的 scaler
        pca_model=pca_model                         # 训练好的 pca 模型
    )

    # 保存这一个对象，它包含了所有需要的东西！
    predictor.save("results_1/long_jump_predictor.pkl")
    print("\n🎉 训练与保存流程全部完成！")


# ==============================================================================
# 4. 预测脚本主逻辑 (predict_main.py)
#    - 模型训练好后，您只需要运行这部分代码来进行新的预测。
# ==============================================================================
def run_prediction():
    """
    使用已保存的预测器对新数据进行预测。
    """
    print("\n" + "="*80)
    print("              开始执行：加载预测器并进行新数据的预测")
    print("="*80)
    
    predictor_path = "results_1/long_jump_predictor.pkl"
    
    if not Path(predictor_path).exists():
        print(f"错误: 预测器文件 '{predictor_path}' 不存在。")
        print("请先运行训练流程 (run_training_pipeline) 来生成该文件。")
        return

    # 1. 只需要加载这一个文件！
    predictor = LongJumpPredictor.load(predictor_path)
    
    # 2. 准备新的原始数据 (这里使用模拟数据代替真实文件读取)
    print("\n[模拟] 准备新的原始数据...")
    
    # 模拟一份新的姿态数据 (来自 excel 文件)
    pose_columns = [f"{i}_{coord}" for i in range(33) for coord in "XY"]
    new_pose_data = pd.DataFrame(np.random.rand(120, 66) * 100, columns=pose_columns)
    new_pose_data.insert(0, 'Frame', range(120))
    
    # 模拟体质数据文件内容
    physique_data = pd.DataFrame({
        '姓名': ['运动者A', '运动者B'], '年龄 (岁)': [23, 21], '身高 (cm)': [178, 165],
        '体重 (kg)': [70, 55], '性别': ['男', '女'], '体脂率 (%)': [14, 22],
        '肌肉重量 (kg)': [45, 30], '骨量 (kg)': [3.8, 2.9], '水分率 (%)': [63, 60],
        '基础代谢 (kcal)': [1650, 1300]
    })
    
    athlete_to_predict = '运动者A'
    
    # 3. 直接调用 predict 方法，得到结果！
    try:
        predicted_score = predictor.predict(
            pose_data=new_pose_data,
            physique_data=physique_data,
            athlete_name=athlete_to_predict,
            is_after_adjustment=True # 假设是调整后的数据
        )
        
        print("\n" + "*"*50)
        print(f"  运动员 '{athlete_to_predict}' 的预测跳远成绩为: {predicted_score:.2f} 米")
        print("*"*50)
        
    except Exception as e:
        print(f"\n❌ 预测过程中出现严重错误: {e}")
        import traceback
        traceback.print_exc()

# ==============================================================================
# 5. 主程序入口
# ==============================================================================
if __name__ == "__main__":
    
    # --- 第一次运行时：先训练模型 ---
    # 说明：取消下面这行代码的注释来运行训练流程。
    # 训练完成后，会自动生成 'results_1/long_jump_predictor.pkl' 文件。
    run_training_pipeline()
    
    print("\n" * 2)
    
    # --- 之后进行预测时：只需运行预测流程 ---
    # 说明：一旦 .pkl 文件生成，您就可以注释掉上面的训练代码，
    # 只运行下面的预测函数即可。
    run_prediction()
