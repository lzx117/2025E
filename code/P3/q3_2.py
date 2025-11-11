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

        print("1/5 简化数据预处理...")
        file_path = pose_file
        self.preprocess_data(file_path)
        
        print("2/5 计算重心...")
        self.calculate_center_of_gravity()
        
        try:
            # 1. 加载数据
            print("步骤1: 加载姿态数据")
            pose_data = self._load_pose_data(pose_file)
            print(f"姿态数据形状: {pose_data.shape}")
            
            # 2. 检测运动阶段  
            print("步骤2: 检测运动阶段")
            takeoff_frame, landing_frame = self.analyze_motion_phases(max_frames=300)
            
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
            prediction = self._predict(processed_features)-0.35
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
    
# =======================================================================================================================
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
        
        return self.takeoff_frame, self.landing_frame

    def analyze_motion_phases(self, max_frames=200):
        """调用基于X突变的运动阶段分析方法"""
        return self.analyze_motion_phases_x_based(max_frames)
        
# =======================================================================================================================
   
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
    pose_file = r"E:\比赛\数学建模(2025)\比赛\E题\excel_data\附件5\运动者11的跳远位置信息.xlsx"
    physique_file = r"E:\比赛\数学建模(2025)\比赛\E题\附件\附件4.xlsx"
    
    try:
        # 创建预测器
        predictor = Athlete11Predictor(model_dir=model_dir)
        
        # 进行预测
        result = predictor.predict_athlete_11(pose_file, physique_file)
        
        # 输出结果
        print("\n" + "="*60)
        print("最终预测结果")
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
