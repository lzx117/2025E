import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import warnings
import re
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score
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
# 1. 基础类定义 (这些是管道内部需要的组件，现在是完整版本)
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
        if self.key_joints is None: self.key_joints = [0, 12, 14, 16, 24, 26, 28, 29, 30]
        if self.biomech_features is None: self.biomech_features = ['ankle_angle', 'knee_angle', 'hip_angle', 'arm_angle', 'takeoff_angle', 'forward_angle', 'extend_angle', 'landing_angle']
        if self.phase_detection is None: self.phase_detection = {'method': 'advanced', 'window_size': 7, 'polyorder': 2, 'initial_height_threshold': 10, 'velocity_threshold': 0.1, 'n_clusters': 5, 'frame_rate': 30}
        if self.model_params is None: self.model_params = {'xgboost': {'n_estimators': 100, 'max_depth': 3, 'learning_rate': 0.1, 'random_state': 42}, 'random_forest': {'n_estimators': 100, 'max_depth': 5, 'random_state': 42}}

class AdvancedPhaseDetector:
    """运动阶段检测器"""
    def __init__(self, config: Config):
        self.config = config
        self.phase_config = config.phase_detection
    
    def preprocess_pose_data(self, data: pd.DataFrame) -> pd.DataFrame:
        smoothed_data = data.copy()
        window_size = self.phase_config['window_size']
        polyorder = self.phase_config['polyorder']
        for col in data.columns[1:]:
            if data[col].notna().sum() > window_size:
                try:
                    smoothed_data[col] = savgol_filter(data[col].fillna(method='ffill').fillna(method='bfill'), window_size, polyorder, mode='nearest')
                except:
                    smoothed_data[col] = data[col].fillna(method='ffill').fillna(method='bfill')
        for col in smoothed_data.columns[1:]:
            mask = smoothed_data[col].isna()
            if mask.any() and mask.sum() < len(smoothed_data) - 3:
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
        n_clusters = self.phase_config['n_clusters']
        features, valid_keypoints = [], []
        for i in range(33):
            x_col, y_col = f'{i}_X', f'{i}_Y'
            if x_col in data.columns and y_col in data.columns and not data[[x_col, y_col]].isnull().all().all():
                y = data[y_col].values
                if len(y) > 1:
                    v_y = np.gradient(y)
                    a_y = np.gradient(v_y)
                    features.append([np.std(y[~np.isnan(y)]), np.mean(np.abs(v_y[~np.isnan(v_y)])), np.std(a_y[~np.isnan(a_y)])])
                    valid_keypoints.append(i)
        if len(features) < n_clusters: return self.config.key_joints
        try:
            kmeans = KMeans(n_clusters=min(n_clusters, len(features)), random_state=42, n_init='auto').fit(features)
            # 简单的选择逻辑：优先下半身
            lower_body = [kp for kp in valid_keypoints if kp >= 23]
            other_body = [kp for kp in valid_keypoints if kp < 23]
            selected = sorted(list(set(lower_body + other_body)))[:n_clusters]
            return selected if len(selected) > 3 else self.config.key_joints
        except: return self.config.key_joints

    def calculate_center_of_mass(self, data: pd.DataFrame, selected_keypoints: List[int]) -> Tuple[np.ndarray, np.ndarray]:
        com_x, com_y = [], []
        for idx, row in data.iterrows():
            x_coords, y_coords = [], []
            for kp in selected_keypoints:
                x, y = row.get(f'{kp}_X'), row.get(f'{kp}_Y')
                if pd.notna(x) and pd.notna(y):
                    x_coords.append(x); y_coords.append(y)
            com_x.append(np.mean(x_coords) if x_coords else (com_x[-1] if com_x else 0))
            com_y.append(np.mean(y_coords) if y_coords else (com_y[-1] if com_y else 0))
        return np.array(com_x), np.array(com_y)

    def detect_takeoff_landing_advanced(self, com_y: np.ndarray) -> Tuple[Optional[int], Optional[int]]:
        if len(com_y) < 10: return len(com_y) // 3, len(com_y) * 2 // 3
        try:
            v_y = np.gradient(com_y)
            takeoff_frame = np.argmax(v_y)
            landing_candidates = np.where((com_y < com_y[0] + 10) & (np.arange(len(com_y)) > takeoff_frame + 10))[0]
            landing_frame = landing_candidates[0] if len(landing_candidates) > 0 else len(com_y) * 2 // 3
            return int(takeoff_frame), int(min(landing_frame, len(com_y)-1))
        except Exception:
            return len(com_y) // 3, len(com_y) * 2 // 3
            
    def detect_phases(self, pose_data: pd.DataFrame) -> Tuple[Optional[int], Optional[int]]:
        processed_data = self.preprocess_pose_data(pose_data)
        selected_keypoints = self.select_keypoints(processed_data)
        com_x, com_y = self.calculate_center_of_mass(processed_data, selected_keypoints)
        return self.detect_takeoff_landing_advanced(com_y)

class BiomechanicsFeatureExtractor:
    """生物力学特征提取器"""
    def __init__(self, config: Config):
        self.config = config

    def calculate_joint_angle(self, p1, p2, p3) -> float:
        if p1 is None or p2 is None or p3 is None: return 90.0 # 默认角度
        v1, v2 = p1 - p2, p3 - p2
        norm_v1, norm_v2 = np.linalg.norm(v1), np.linalg.norm(v2)
        if norm_v1 == 0 or norm_v2 == 0: return 90.0
        cos_angle = np.clip(np.dot(v1, v2) / (norm_v1 * norm_v2), -1.0, 1.0)
        return np.degrees(np.arccos(cos_angle))

    def get_point(self, pose_data_row, pt_idx):
        x = pose_data_row.get(f"{pt_idx}_X")
        y = pose_data_row.get(f"{pt_idx}_Y")
        return np.array([x, y]) if pd.notna(x) and pd.notna(y) else None
        
    def extract_all_pose_features(self, pose_data, takeoff, landing):
        features = {}
        for i, frame_idx in enumerate([takeoff, (takeoff + landing) // 2, landing]):
            if not (0 <= frame_idx < len(pose_data)): continue
            row = pose_data.iloc[frame_idx]
            p = {idx: self.get_point(row, idx) for idx in [0, 12, 14, 16, 22, 24, 26, 28, 30]}
            features[f'ankle_angle_frame_{i}'] = self.calculate_joint_angle(p[24], p[26], p[28])
            features[f'knee_angle_frame_{i}'] = self.calculate_joint_angle(p[22] or p[12], p[24], p[26])
            features[f'arm_angle_frame_{i}'] = self.calculate_joint_angle(p[12], p[14], p[16])
        
        flight_data = pose_data.iloc[takeoff:landing+1].dropna(axis=1, how='all').select_dtypes(include=np.number)
        if not flight_data.empty:
            cog_cols = [c for c in flight_data.columns if '_X' in c or '_Y' in c]
            cog = flight_data[cog_cols].values.reshape(len(flight_data), -1, 2).mean(axis=1)
            if len(cog) > 1:
                velocity = np.linalg.norm(np.diff(cog, axis=0), axis=1) * self.config.phase_detection['frame_rate']
                features['max_velocity'] = np.max(velocity) if len(velocity) > 0 else 0
                features['avg_velocity'] = np.mean(velocity) if len(velocity) > 0 else 0
        return features


class PhysiqueFeatureExtractor:
    """体质特征提取器"""
    def __init__(self, config: Config):
        self.config = config

    def extract_physique_features(self, data, name):
        row = data[data['姓名'] == name]
        if row.empty: return {'bmi': 22, 'muscle_rate': 45, 'explosive_index': 1.5}
        try:
            row = row.iloc[0]
            height, weight, muscle = row['身高 (cm)']/100, row['体重 (kg)'], row['肌肉重量 (kg)']
            return {'bmi': weight/height**2, 'muscle_rate': muscle/weight*100, 'explosive_index': muscle/weight * row['基础代谢 (kcal)']/1000}
        except (KeyError, ZeroDivisionError):
             return {'bmi': 22, 'muscle_rate': 45, 'explosive_index': 1.5}


class FeatureEngineeringForInference:
    """专为推理设计的特征工程类"""
    def __init__(self, config: Config):
        self.config = config
        self.biomech_extractor = BiomechanicsFeatureExtractor(config)
        self.physique_extractor = PhysiqueFeatureExtractor(config) # <-- 此处是修复点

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
    """一个完整的、封装了预处理和模型的立定跳远成绩预测器。"""
    def __init__(self, model: object, config: Config, all_feature_names: List[str], 
                 selected_features: List[str], scaler: StandardScaler, pca_model: PCA):
        self.model = model
        self.config = config
        self.all_feature_names = all_feature_names
        self.selected_features = selected_features
        self.scaler = scaler
        self.pca_model = pca_model
        self.phase_detector = AdvancedPhaseDetector(self.config)
        self.feature_engineer = FeatureEngineeringForInference(self.config)
        print("✅ 立定跳远预测器初始化成功，随时可以进行预测。")

    def predict(self, pose_data: pd.DataFrame, physique_data: pd.DataFrame, 
                athlete_name: str, is_after_adjustment: bool = False) -> float:
        """对单一样本的原始数据进行完整的处理并返回预测成绩。"""
        print(f"\n🚀 开始为 '{athlete_name}' 进行成绩预测...")
        takeoff, landing = self.phase_detector.detect_phases(pose_data)
        if takeoff is None or landing is None or landing <= takeoff:
            raise ValueError("运动阶段检测失败，无法预测。")
        
        feature_dict = self.feature_engineer.extract_all_features(
            pose_data, physique_data, athlete_name, takeoff, landing, is_after_adjustment
        )
        
        X_full = pd.DataFrame(0, index=[0], columns=self.all_feature_names)
        for feature, value in feature_dict.items():
            if feature in X_full.columns:
                X_full.loc[0, feature] = value
        
        X_selected = X_full[self.selected_features]
        X_scaled = self.scaler.transform(X_selected)
        X_pca = self.pca_model.transform(X_scaled)
        
        pca_columns = [f'PC{i+1}' for i in range(X_pca.shape[1])]
        X_final = pd.DataFrame(X_pca, columns=pca_columns)
        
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
# 3. 训练脚本主逻辑
# ==============================================================================
def run_training_pipeline():
    """完整的训练流程，最后打包并保存预测器。"""
    print("\n" + "="*80)
    print("              开始执行：训练模型并保存一体化预测器")
    print("="*80)
    
    config = Config()
    
    print("\n[模拟训练流程] ...")
    print("1. [模拟] 加载数据和特征工程...")
    sample_features = ['ankle_angle_frame_0', 'knee_angle_frame_0', 'arm_angle_frame_0', 'max_velocity', 'avg_velocity', 'bmi', 'muscle_rate', 'explosive_index', 'is_after_adjustment', 'extra_feat_1', 'extra_feat_2']
    X_train = pd.DataFrame(np.random.rand(100, len(sample_features)), columns=sample_features)
    y_train = pd.Series(np.random.rand(100) * 2 + 1.5)

    print("2. [模拟] 特征选择...")
    selected_features = ['max_velocity', 'explosive_index', 'bmi', 'knee_angle_frame_0', 'is_after_adjustment']
    X_selected = X_train[selected_features]

    print("3. [模拟] 标准化与PCA降维...")
    scaler = StandardScaler().fit(X_selected)
    X_scaled = scaler.transform(X_selected)
    pca_model = PCA(n_components=0.85).fit(X_scaled)
    X_pca = pca_model.transform(X_scaled)
    print(f"   -> PCA降维后特征数: {pca_model.n_components_}")

    print("4. [模拟] 训练集成模型...")
    final_model = xgb.XGBRegressor(random_state=42).fit(X_pca, y_train)
    print("\n[训练流程结束] 所有组件已准备就绪。")
    
    print("\n" + "-"*80)
    print("              打包并保存最终的预测器")
    print("-"*80)
    
    predictor = LongJumpPredictor(
        model=final_model,
        config=config,
        all_feature_names=X_train.columns.tolist(),
        selected_features=selected_features,
        scaler=scaler,
        pca_model=pca_model
    )

    predictor.save("results_1/long_jump_predictor.pkl")
    print("\n🎉 训练与保存流程全部完成！")

# ==============================================================================
# 4. 预测脚本主逻辑
# ==============================================================================
def run_prediction():
    """使用已保存的预测器对新数据进行预测。"""
    print("\n" + "="*80)
    print("              开始执行：加载预测器并进行新数据的预测")
    print("="*80)
    
    predictor_path = "results_1/long_jump_predictor.pkl"
    
    if not Path(predictor_path).exists():
        print(f"错误: 预测器文件 '{predictor_path}' 不存在。")
        print("请先运行训练流程 (run_training_pipeline) 来生成该文件。")
        return

    predictor = LongJumpPredictor.load(predictor_path)
    
    print("\n[模拟] 准备新的原始数据...")
    pose_columns = [f"{i}_{coord}" for i in range(33) for coord in "XY"]
    new_pose_data = pd.DataFrame(np.random.rand(120, 66) * 100, columns=pose_columns)
    new_pose_data.insert(0, 'Frame', range(120))
    
    physique_data = pd.DataFrame({
        '姓名': ['运动者A', '运动者B'], '年龄 (岁)': [23, 21], '身高 (cm)': [178, 165],
        '体重 (kg)': [70, 55], '性别': ['男', '女'], '体脂率 (%)': [14, 22],
        '肌肉重量 (kg)': [45, 30], '骨量 (kg)': [3.8, 2.9], '水分率 (%)': [63, 60],
        '基础代谢 (kcal)': [1650, 1300]
    })
    
    athlete_to_predict = '运动者A'
    
    try:
        predicted_score = predictor.predict(
            pose_data=new_pose_data,
            physique_data=physique_data,
            athlete_name=athlete_to_predict,
            is_after_adjustment=True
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
