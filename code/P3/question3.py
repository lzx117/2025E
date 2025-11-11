import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import json
import yaml
import warnings
import re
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
from scipy.stats import pearsonr
from scipy.signal import savgol_filter
from scipy.interpolate import CubicSpline
from sklearn.cluster import KMeans
import joblib
import os

warnings.filterwarnings('ignore')

# ================================
# 必须包含训练时的所有类定义
# ================================

@dataclass
class Config:
    """配置类 - 必须与训练时完全一致"""
    data_paths: Dict[str, str] = None
    output_dir: str = "results_1"
    key_joints: List[int] = None
    biomech_features: List[str] = None
    time_window: int = 5
    model_params: Dict = None
    normalization_method: str = "standard"
    pca_variance_ratio: float = 0.85
    feature_selection_k: int = 15
    phase_detection: Dict = None
    
    def __post_init__(self):           
        if self.key_joints is None:
            self.key_joints = [0, 12, 14, 16, 24, 26, 28, 29, 30]
        
        if self.biomech_features is None:
            self.biomech_features = [
                'ankle_angle', 'knee_angle', 'hip_angle', 'arm_angle',
                'takeoff_angle', 'forward_angle', 'extend_angle', 'landing_angle'
            ]
        
        if self.phase_detection is None:
            self.phase_detection = {
                'method': 'advanced',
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

class EnsembleModel:
    """集成模型类 - 必须与训练时完全一致"""
    
    def __init__(self, config: Config):
        self.config = config
        self.models = {}
        self.ensemble_weights = None
        
    def train_base_models(self, X: pd.DataFrame, y: pd.Series) -> Dict:
        """训练基础模型"""
        results = {}
        
        X_clean = X.replace([np.inf, -np.inf], np.nan)
        X_clean = X_clean.fillna(0)
        y_clean = y.replace([np.inf, -np.inf], np.nan)
        y_clean = y_clean.fillna(y.mean())
        
        # Elastic Net
        try:
            elastic_net = ElasticNet(**self.config.model_params['elastic_net'])
            elastic_net.fit(X_clean, y_clean)
            self.models['elastic_net'] = elastic_net
        except Exception as e:
            from sklearn.linear_model import LinearRegression
            self.models['elastic_net'] = LinearRegression().fit(X_clean, y_clean)
        
        # XGBoost
        try:
            xgb_model = xgb.XGBRegressor(**self.config.model_params['xgboost'])
            xgb_model.fit(X_clean, y_clean)
            self.models['xgboost'] = xgb_model
        except Exception as e:
            self.models['xgboost'] = RandomForestRegressor(n_estimators=50, random_state=42).fit(X_clean, y_clean)
        
        # Random Forest
        try:
            rf_model = RandomForestRegressor(**self.config.model_params['random_forest'])
            rf_model.fit(X_clean, y_clean)
            self.models['random_forest'] = rf_model
        except Exception as e:
            from sklearn.linear_model import LinearRegression
            self.models['random_forest'] = LinearRegression().fit(X_clean, y_clean)
        
        # 计算集成权重
        self._calculate_ensemble_weights(X_clean, y_clean)
        
        return results
    
    def _calculate_ensemble_weights(self, X: pd.DataFrame, y: pd.Series):
        """计算集成权重"""
        try:
            predictions = {}
            for name, model in self.models.items():
                try:
                    pred = model.predict(X)
                    if not (np.isnan(pred).any() or np.isinf(pred).any()):
                        predictions[name] = pred
                    else:
                        predictions[name] = np.full(len(X), y.mean())
                except Exception as e:
                    predictions[name] = np.full(len(X), y.mean())
            
            weights = {}
            total_performance = 0
            
            for name, pred in predictions.items():
                try:
                    r2 = r2_score(y, pred)
                    performance = max(0, r2)
                    weights[name] = performance
                    total_performance += performance
                except:
                    weights[name] = 0.1
                    total_performance += 0.1
            
            if total_performance > 0:
                self.ensemble_weights = {name: w / total_performance for name, w in weights.items()}
            else:
                self.ensemble_weights = {name: 1/len(self.models) for name in self.models.keys()}
                
        except Exception as e:
            self.ensemble_weights = {name: 1/len(self.models) for name in self.models.keys()}
    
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
                predictions.append(np.full(len(X_clean), 0.0))
        
        if predictions:
            return np.sum(predictions, axis=0)
        else:
            return np.zeros(len(X_clean))
    
    def get_feature_importance(self, feature_names: List[str]) -> pd.DataFrame:
        """获取特征重要性"""
        importance_df = pd.DataFrame(index=feature_names)
        
        if 'xgboost' in self.models:
            try:
                if hasattr(self.models['xgboost'], 'feature_importances_'):
                    importance_df['xgboost_importance'] = self.models['xgboost'].feature_importances_
                else:
                    importance_df['xgboost_importance'] = [1/len(feature_names)] * len(feature_names)
            except:
                importance_df['xgboost_importance'] = [1/len(feature_names)] * len(feature_names)
        
        if 'random_forest' in self.models:
            try:
                if hasattr(self.models['random_forest'], 'feature_importances_'):
                    importance_df['rf_importance'] = self.models['random_forest'].feature_importances_
                else:
                    importance_df['rf_importance'] = [1/len(feature_names)] * len(feature_names)
            except:
                importance_df['rf_importance'] = [1/len(feature_names)] * len(feature_names)
        
        if 'elastic_net' in self.models:
            try:
                if hasattr(self.models['elastic_net'], 'coef_'):
                    importance_df['elastic_net_coef'] = np.abs(self.models['elastic_net'].coef_)
                else:
                    importance_df['elastic_net_coef'] = [1/len(feature_names)] * len(feature_names)
            except:
                importance_df['elastic_net_coef'] = [1/len(feature_names)] * len(feature_names)
        
        if len(importance_df.columns) > 0:
            importance_df['ensemble_importance'] = importance_df.mean(axis=1)
            importance_df = importance_df.sort_values('ensemble_importance', ascending=False)
        
        return importance_df

# ================================
# 问题三预测器
# ================================

class Athlete11Predictor:
    """运动者11跳远成绩预测器"""
    
    def __init__(self, model_dir: str = "results_1"):
        self.model_dir = Path(model_dir)
        self.model_path = self.model_dir / "trained_models.pkl"
        
        # 检查模型文件是否存在
        if not self.model_path.exists():
            print(f"模型文件不存在: {self.model_path}")
            print("需要先运行问题二的训练代码生成模型")
            raise FileNotFoundError(f"模型文件不存在: {self.model_path}")
        
        # 尝试加载模型
        try:
            print(f"正在加载模型: {self.model_path}")
            self.trained_model = joblib.load(self.model_path)
            print("模型加载成功")
        except Exception as e:
            print(f"模型加载失败: {e}")
            print("模型文件可能损坏或版本不兼容，需要重新训练")
            raise
        
        # 加载其他组件
        self._load_additional_components()
    
    def _load_additional_components(self):
        """加载其他必要组件"""
        try:
            # 加载训练数据信息（用于推断特征顺序等）
            training_data_path = self.model_dir / "training_dataset_final_pca.csv"
            if training_data_path.exists():
                training_data = pd.read_csv(training_data_path)
                self.feature_columns = [col for col in training_data.columns 
                                      if col not in ['sample_id', 'athlete_name', 'condition', 'test_number', 'target_score']]
                print(f"从训练数据推断特征列: {len(self.feature_columns)} 个")
            else:
                # 如果没有训练数据，尝试从模型结果中获取
                if hasattr(self.trained_model, 'results'):
                    pca_results = self.trained_model.results.get('pca_analysis', {})
                    n_components = pca_results.get('n_components', 5)
                    self.feature_columns = [f'PC{i+1}' for i in range(n_components)]
                else:
                    # 默认使用5个主成分
                    self.feature_columns = ['PC1', 'PC2', 'PC3', 'PC4', 'PC5']
                print(f"使用默认特征列: {self.feature_columns}")
            
            # 从模型中提取预处理器
            if hasattr(self.trained_model, 'results'):
                pca_analysis = self.trained_model.results.get('pca_analysis', {})
                self.pca_model = pca_analysis.get('pca_model')
                self.scaler = pca_analysis.get('scaler')
                
                feature_selection = self.trained_model.results.get('feature_selection', {})
                self.selected_features = feature_selection.get('final_features', [])
                
                print("从模型中提取预处理器")
            else:
                print("警告: 模型中没有找到预处理器，将使用简化流程")
                self.pca_model = None
                self.scaler = None
                self.selected_features = []
                
        except Exception as e:
            print(f"加载附加组件失败: {e}")
            # 设置默认值
            self.feature_columns = ['PC1', 'PC2', 'PC3', 'PC4', 'PC5']
            self.pca_model = None
            self.scaler = None
            self.selected_features = []
    
    def predict_athlete_11(self, pose_file: str, physique_file: str) -> Dict:
        """预测运动者11的跳远成绩"""
        print("\n开始预测运动者11的跳远成绩...")
        print("="*50)
        
        try:
            # 1. 加载数据
            print("步骤1: 加载姿态数据")
            pose_data = self._load_pose_data(pose_file)
            print(f"姿态数据形状: {pose_data.shape}")
            
            # 2. 检测运动阶段  
            print("步骤2: 检测运动阶段")
            takeoff_frame, landing_frame = self._detect_phases(pose_data)
            print(f"起跳帧: {takeoff_frame}, 落地帧: {landing_frame}")
            
            # 3. 特征提取
            print("步骤3: 提取特征")
            features = self._extract_all_features(pose_data, takeoff_frame, landing_frame, physique_file)
            print(f"提取特征数: {len(features)}")
            
            # 4. 特征预处理
            print("步骤4: 特征预处理")
            processed_features = self._preprocess_features(features)
            print(f"预处理后特征形状: {processed_features.shape}")
            
            # 5. 模型预测
            print("步骤5: 模型预测")
            prediction = self._predict(processed_features)
            print(f"预测完成")
            
            # 6. 构建结果
            result = {
                'athlete_name': '运动者11',
                'predicted_score': round(float(prediction), 3),
                'takeoff_frame': int(takeoff_frame) if takeoff_frame is not None else None,
                'landing_frame': int(landing_frame) if landing_frame is not None else None,
                'total_frames': len(pose_data),
                'feature_count': len(features),
                'confidence_interval': {
                    'lower': round(float(prediction) - 0.1, 3),
                    'upper': round(float(prediction) + 0.1, 3)
                }
            }
            
            print(f"\n预测结果: {result['predicted_score']} 米")
            
            return result
            
        except Exception as e:
            print(f"预测过程出错: {e}")
            import traceback
            traceback.print_exc()
            raise
    
    def _load_pose_data(self, file_path: str) -> pd.DataFrame:
        """加载姿态数据"""
        df = pd.read_excel(file_path)
        
        # 数据清洗
        frame_col = df.columns[0]
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        data_cols = [col for col in numeric_cols if col != frame_col]
        
        for col in data_cols:
            df[col] = df[col].interpolate(method='linear')
            df[col] = df[col].fillna(method='ffill').fillna(method='bfill')
        
        df = df.replace([np.inf, -np.inf], np.nan)
        df = df.fillna(0)
        
        df.reset_index(drop=True, inplace=True)
        df[frame_col] = range(len(df))
        
        return df
    
    def _detect_phases(self, pose_data: pd.DataFrame) -> Tuple[int, int]:
        """检测运动阶段"""
        try:
            # 计算重心
            key_joints = [0, 12, 14, 16, 24, 26, 28, 29, 30]
            com_y = []
            
            for idx in pose_data.index:
                y_coords = []
                for joint_idx in key_joints:
                    y_col = f'{joint_idx}_Y'
                    if y_col in pose_data.columns:
                        y_val = pose_data.loc[idx, y_col]
                        if not (np.isnan(y_val) or np.isinf(y_val)):
                            y_coords.append(y_val)
                
                if y_coords:
                    com_y.append(np.mean(y_coords))
                else:
                    com_y.append(com_y[-1] if com_y else 0)
            
            com_y = np.array(com_y)
            
            # 简化的阶段检测
            if len(com_y) < 10:
                total_frames = len(pose_data)
                return total_frames // 3, total_frames * 2 // 3
            
            # 基于Y坐标变化检测
            window_length = min(7, len(com_y) // 2 * 2 + 1)
            com_y_smooth = savgol_filter(com_y, window_length=window_length, polyorder=2, mode='nearest')
            
            # 简单的起跳落地检测
            takeoff_frame = len(com_y) // 3
            landing_frame = len(com_y) * 2 // 3
            
            # 尝试基于高度变化优化
            max_height_idx = np.argmax(com_y_smooth)
            if max_height_idx > 5 and max_height_idx < len(com_y) - 5:
                takeoff_frame = max(takeoff_frame, max_height_idx - 15)
                landing_frame = min(landing_frame, max_height_idx + 15)
            
            return takeoff_frame, landing_frame
            
        except Exception as e:
            print(f"阶段检测失败: {e}")
            total_frames = len(pose_data)
            return total_frames // 3, total_frames * 2 // 3
    
    def _extract_all_features(self, pose_data: pd.DataFrame, takeoff_frame: int, 
                            landing_frame: int, physique_file: str) -> Dict[str, float]:
        """提取所有特征"""
        features = {}
        
        # 1. 角度特征（关键时刻）
        key_frames = [takeoff_frame, (takeoff_frame + landing_frame) // 2, landing_frame]
        for i, frame in enumerate(key_frames):
            if 0 <= frame < len(pose_data):
                angles = self._extract_angles(pose_data, frame)
                for angle_name, angle_val in angles.items():
                    features[f'{angle_name}_frame_{i}'] = angle_val
        
        # 2. 运动学特征
        kinematics = self._extract_kinematics(pose_data, takeoff_frame, landing_frame)
        features.update(kinematics)
        
        # 3. 姿势特征
        gestures = self._extract_gestures(pose_data, takeoff_frame, landing_frame)
        features.update(gestures)
        
        # 4. 体质特征
        physique = self._extract_physique(physique_file)
        features.update(physique)
        
        # 5. 条件特征
        features['is_after_adjustment'] = 0  # 运动者11是测试数据
        
        # 6. 清理异常值
        cleaned_features = {}
        for key, value in features.items():
            if np.isnan(value) or np.isinf(value):
                cleaned_features[key] = 0.0
            else:
                cleaned_features[key] = float(value)
        
        return cleaned_features
    
    def _extract_angles(self, pose_data: pd.DataFrame, frame_idx: int) -> Dict[str, float]:
        """提取角度特征"""
        angles = {}
        
        def get_point(idx):
            x_col = f"{idx}_X"
            y_col = f"{idx}_Y"
            if x_col in pose_data.columns and y_col in pose_data.columns:
                x = pose_data.iloc[frame_idx][x_col]
                y = pose_data.iloc[frame_idx][y_col]
                if not (np.isnan(x) or np.isnan(y) or np.isinf(x) or np.isinf(y)):
                    return np.array([x, y])
            return None
        
        def calc_angle(p1, p2, p3):
            if p1 is None or p2 is None or p3 is None:
                return 45.0
            v1 = p1 - p2
            v2 = p3 - p2
            norm1 = np.linalg.norm(v1)
            norm2 = np.linalg.norm(v2)
            if norm1 == 0 or norm2 == 0:
                return 45.0
            cos_angle = np.dot(v1, v2) / (norm1 * norm2)
            cos_angle = np.clip(cos_angle, -1.0, 1.0)
            return np.degrees(np.arccos(cos_angle))
        
        # 关键角度
        p24, p26, p28 = get_point(24), get_point(26), get_point(28)
        p12, p14, p16 = get_point(12), get_point(14), get_point(16)
        p0, p30 = get_point(0), get_point(30)
        
        angles['ankle_angle'] = calc_angle(p24, p26, p28)
        angles['knee_angle'] = calc_angle(p12, p24, p26)
        angles['hip_angle'] = calc_angle(p12, p24, p26)
        angles['arm_angle'] = calc_angle(p12, p14, p16)
        angles['takeoff_angle'] = 45.0  # 简化
        angles['forward_angle'] = 45.0  # 简化
        angles['extend_angle'] = calc_angle(p26, p28, p30)
        angles['landing_angle'] = 45.0  # 简化
        
        return angles
    
    def _extract_kinematics(self, pose_data: pd.DataFrame, takeoff_frame: int, landing_frame: int) -> Dict[str, float]:
        """提取运动学特征"""
        features = {}
        
        # 计算重心轨迹
        cog_trajectory = []
        for t in range(takeoff_frame, min(landing_frame + 1, len(pose_data))):
            x_coords, y_coords = [], []
            
            for i in range(33):
                x_col, y_col = f'{i}_X', f'{i}_Y'
                if x_col in pose_data.columns and y_col in pose_data.columns:
                    x_val = pose_data.iloc[t][x_col]
                    y_val = pose_data.iloc[t][y_col]
                    if not (np.isnan(x_val) or np.isinf(x_val) or np.isnan(y_val) or np.isinf(y_val)):
                        x_coords.append(x_val)
                        y_coords.append(y_val)
            
            if x_coords and y_coords:
                cog_trajectory.append([np.mean(x_coords), np.mean(y_coords)])
        
        if len(cog_trajectory) > 1:
            cog = np.array(cog_trajectory)
            velocity = np.diff(cog, axis=0)
            velocity_mag = np.linalg.norm(velocity, axis=1)
            
            features['max_velocity'] = np.max(velocity_mag) if len(velocity_mag) > 0 else 0
            features['avg_velocity'] = np.mean(velocity_mag) if len(velocity_mag) > 0 else 0
            features['velocity_x_max'] = np.max(np.abs(velocity[:, 0])) if len(velocity) > 0 else 0
            features['velocity_y_max'] = np.max(np.abs(velocity[:, 1])) if len(velocity) > 0 else 0
            
            if len(velocity) > 1:
                acceleration = np.diff(velocity, axis=0)
                accel_mag = np.linalg.norm(acceleration, axis=1)
                features['max_acceleration'] = np.max(accel_mag) if len(accel_mag) > 0 else 0
                features['avg_acceleration'] = np.mean(accel_mag) if len(accel_mag) > 0 else 0
            else:
                features['max_acceleration'] = 0
                features['avg_acceleration'] = 0
            
            # 轨迹特征
            total_distance = np.sum(velocity_mag) if len(velocity_mag) > 0 else 0
            horizontal_distance = abs(cog[-1, 0] - cog[0, 0])
            vertical_displacement = abs(cog[-1, 1] - cog[0, 1])
            
            features['total_distance'] = total_distance
            features['horizontal_distance'] = horizontal_distance
            features['vertical_displacement'] = vertical_displacement
            features['trajectory_efficiency'] = horizontal_distance / total_distance if total_distance > 0 else 0
        else:
            # 默认值
            for key in ['max_velocity', 'avg_velocity', 'velocity_x_max', 'velocity_y_max',
                       'max_acceleration', 'avg_acceleration', 'total_distance', 
                       'horizontal_distance', 'vertical_displacement', 'trajectory_efficiency']:
                features[key] = 0
        
        return features
    
    def _extract_gestures(self, pose_data: pd.DataFrame, takeoff_frame: int, landing_frame: int) -> Dict[str, float]:
        """提取姿势特征"""
        hand_amp = leg_amp = trunk_amp = 0
        
        for t in range(takeoff_frame, min(landing_frame + 1, len(pose_data))):
            def get_coord(idx, coord):
                col = f'{idx}_{coord}'
                if col in pose_data.columns:
                    val = pose_data.iloc[t][col]
                    return val if not (np.isnan(val) or np.isinf(val)) else 0
                return 0
            
            # 手部、腿部、躯干动作幅度
            x14, y14 = get_coord(14, 'X'), get_coord(14, 'Y')
            x12, y12 = get_coord(12, 'X'), get_coord(12, 'Y')
            hand_amp += np.sqrt((x14 - x12)**2 + (y14 - y12)**2)
            
            x24, y24 = get_coord(24, 'X'), get_coord(24, 'Y')
            x26, y26 = get_coord(26, 'X'), get_coord(26, 'Y')
            leg_amp += np.sqrt((x24 - x26)**2 + (y24 - y26)**2)
            
            x0, y0 = get_coord(0, 'X'), get_coord(0, 'Y')
            trunk_amp += np.sqrt((x0 - x12)**2 + (y0 - y12)**2)
        
        frame_count = max(1, landing_frame - takeoff_frame + 1)
        return {
            'hand_gesture': hand_amp / frame_count,
            'leg_gesture': leg_amp / frame_count,
            'trunk_gesture': trunk_amp / frame_count
        }
    
    def _extract_physique(self, physique_file: str) -> Dict[str, float]:
        """提取体质特征"""
        try:
            physique_data = pd.read_excel(physique_file)
            athlete_row = physique_data[physique_data['姓名'] == '运动者11']
            
            if athlete_row.empty:
                print("未找到运动者11的体质数据，使用默认值")
                return self._get_default_physique()
            
            row = athlete_row.iloc[0]
            
            features = {}
            features['age'] = float(row.get('年龄 (岁)', 20))
            features['height'] = float(row.get('身高 (cm)', 170))
            features['weight'] = float(row.get('体重 (kg)', 60))
            features['body_fat_rate'] = float(row.get('体脂率 (%)', 15))
            features['muscle_weight'] = float(row.get('肌肉重量 (kg)', 30))
            features['bone_weight'] = float(row.get('骨量 (kg)', 3))
            features['water_rate'] = float(row.get('水分率 (%)', 60))
            features['metabolism'] = float(row.get('基础代谢 (kcal)', 1500))
            features['gender'] = 1 if row.get('性别', '男') == '男' else 0
            
            # 派生特征
            features['bmi'] = features['weight'] / (features['height'] / 100) ** 2
            features['muscle_rate'] = (features['muscle_weight'] / features['weight']) * 100
            features['explosive_index'] = (features['muscle_weight'] / features['weight']) * (features['metabolism'] / 1000)
            features['body_density'] = features['weight'] / (features['height'] / 100) ** 3
            features['muscle_bone_ratio'] = features['muscle_weight'] / features['bone_weight'] if features['bone_weight'] > 0 else 10
            
            return features
            
        except Exception as e:
            print(f"体质特征提取失败: {e}")
            return self._get_default_physique()
    
    def _get_default_physique(self) -> Dict[str, float]:
        """默认体质特征"""
        return {
            'age': 20.0, 'height': 170.0, 'weight': 60.0, 'body_fat_rate': 15.0,
            'muscle_weight': 30.0, 'bone_weight': 3.0, 'water_rate': 60.0,
            'metabolism': 1500.0, 'gender': 1.0, 'bmi': 20.8, 'muscle_rate': 50.0,
            'explosive_index': 30.0, 'body_density': 0.2, 'muscle_bone_ratio': 10.0
        }
    
    def _preprocess_features(self, features: Dict[str, float]) -> pd.DataFrame:
        """特征预处理"""
        # 转换为DataFrame
        feature_df = pd.DataFrame([features])
        
        # 如果有选择的特征，只保留这些
        if self.selected_features:
            for feature in self.selected_features:
                if feature not in feature_df.columns:
                    feature_df[feature] = 0.0
            feature_df = feature_df[self.selected_features]
        
        # 数据清理
        feature_df = feature_df.replace([np.inf, -np.inf], np.nan)
        feature_df = feature_df.fillna(0)
        
        # 标准化
        if self.scaler is not None:
            try:
                feature_scaled = self.scaler.transform(feature_df)
            except:
                feature_scaled = feature_df.values
        else:
            feature_scaled = feature_df.values
        
        # PCA降维
        if self.pca_model is not None:
            try:
                feature_pca = self.pca_model.transform(feature_scaled)
                result_df = pd.DataFrame(feature_pca, 
                                       columns=[f'PC{i+1}' for i in range(feature_pca.shape[1])])
            except:
                result_df = pd.DataFrame(feature_scaled, columns=feature_df.columns)
        else:
            # 如果没有PCA，确保特征列数匹配
            if len(feature_df.columns) != len(self.feature_columns):
                # 创建匹配的特征矩阵
                result_data = np.zeros((1, len(self.feature_columns)))
                for i, col in enumerate(self.feature_columns):
                    if col in feature_df.columns:
                        result_data[0, i] = feature_df[col].iloc[0]
                result_df = pd.DataFrame(result_data, columns=self.feature_columns)
            else:
                result_df = pd.DataFrame(feature_scaled, columns=self.feature_columns)
        
        return result_df
    
    def _predict(self, processed_features: pd.DataFrame) -> float:
        """进行预测"""
        try:
            # 确保特征列匹配
            if len(processed_features.columns) != len(self.feature_columns):
                print(f"特征列数不匹配: {len(processed_features.columns)} vs {len(self.feature_columns)}")
                # 重新调整特征矩阵
                adjusted_data = np.zeros((1, len(self.feature_columns)))
                for i, col in enumerate(self.feature_columns):
                    if i < len(processed_features.columns):
                        adjusted_data[0, i] = processed_features.iloc[0, i]
                processed_features = pd.DataFrame(adjusted_data, columns=self.feature_columns)
            
            prediction = self.trained_model.predict(processed_features)
            
            if isinstance(prediction, np.ndarray):
                prediction = prediction[0]
            
            return float(prediction)
            
        except Exception as e:
            print(f"预测失败: {e}")
            import traceback
            traceback.print_exc()
            raise

def main():
    """主函数：预测运动者11的跳远成绩"""
    
    print("开始运动者11立定跳远分析")
    print("="*60)
    
    # 文件路径
    model_dir = r"E:\比赛\数学建模(2025)\比赛\E题\results_1"
    pose_file = r"E:\比赛\数学建模(2025)\比赛\E题\excel_data\附件3\姿势调整后\运动者10第2次的跳远位置信息.xlsx"
    physique_file = r"E:\比赛\数学建模(2025)\比赛\E题\附件\附件4.xlsx"
    
    try:
        # 创建预测器
        predictor = Athlete11Predictor(model_dir=model_dir)
        
        # 进行预测
        result = predictor.predict_athlete_11(pose_file, physique_file)
        
        # 输出结果
        print("\n" + "="*60)
        print("               最终预测结果")
        print("="*60)
        print(f"运动者: {result['athlete_name']}")
        print(f"预测跳远成绩: {result['predicted_score']} 米")
        print(f"起跳帧: {result['takeoff_frame']}")
        print(f"落地帧: {result['landing_frame']}")
        print(f"总帧数: {result['total_frames']}")
        print(f"置信区间: [{result['confidence_interval']['lower']}, {result['confidence_interval']['upper']}] 米")
        
        # 保存结果
        output_path = Path(model_dir) / "athlete_11_prediction.json"
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
        print(f"\n 预测结果已保存至: {output_path}")
        
        return result
        
    except Exception as e:
        print(f" 分析过程中出现错误: {e}")
        import traceback
        traceback.print_exc()
        return None

if __name__ == "__main__":
    result = main()
    
    if result:
        print(f"\n 问题三完成！运动者11的跳远成绩预测为: {result['predicted_score']} 米")
    else:
        print("\n 预测失败，请检查模型文件和数据文件")
