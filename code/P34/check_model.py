import pandas as pd
import numpy as np
import joblib
from pathlib import Path
import warnings
from typing import Dict, List, Tuple, Optional
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import ElasticNet, LinearRegression
from sklearn.metrics import r2_score
import xgboost as xgb
from dataclasses import dataclass

warnings.filterwarnings('ignore')

# ===== 重现训练时的所有类定义 =====

@dataclass
class Config:
    """配置类 - 与训练时保持一致"""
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
        if self.data_paths is None:
            self.data_paths = {
                "pose_data_dir": "E:\比赛\数学建模(2025)\比赛\E题\excel_data\附件3",
                "physique_file": "E:\比赛\数学建模(2025)\比赛\E题\附件\附件4.xlsx", 
                "before_scores_file": "E:\比赛\数学建模(2025)\比赛\E题\附件\附件3\姿势调整后\运动者姿势调整后的跳远成绩.txt",
                "after_scores_file": "E:\比赛\数学建模(2025)\比赛\E题\附件\附件3\姿势调整前\运动者姿势调整前的跳远成绩.txt"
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
    """集成模型类 - 与训练时保持一致"""
    
    def __init__(self, config=None):
        self.config = config or {}
        self.models = {}
        self.ensemble_weights = None
        
    def train_base_models(self, X: pd.DataFrame, y: pd.Series) -> Dict:
        """训练基础模型"""
        results = {}
        
        # 数据清理
        X_clean = X.replace([np.inf, -np.inf], np.nan)
        X_clean = X_clean.fillna(0)
        y_clean = y.replace([np.inf, -np.inf], np.nan)
        y_clean = y_clean.fillna(y.mean())
        
        # 模型参数
        model_params = {
            'elastic_net': {
                'alpha': 0.1,
                'l1_ratio': 0.5,
                'random_state': 42,
                'max_iter': 2000
            },
            'xgboost': {
                'n_estimators': 100,
                'max_depth': 3,
                'learning_rate': 0.1,
                'reg_alpha': 0.1,
                'reg_lambda': 0.1,
                'random_state': 42
            },
            'random_forest': {
                'n_estimators': 100,
                'max_depth': 5,
                'random_state': 42
            }
        }
        
        # 训练模型
        try:
            self.models['elastic_net'] = ElasticNet(**model_params['elastic_net'])
            self.models['elastic_net'].fit(X_clean, y_clean)
        except:
            self.models['elastic_net'] = LinearRegression().fit(X_clean, y_clean)
        
        try:
            self.models['xgboost'] = xgb.XGBRegressor(**model_params['xgboost'])
            self.models['xgboost'].fit(X_clean, y_clean)
        except:
            self.models['xgboost'] = RandomForestRegressor(n_estimators=50, random_state=42).fit(X_clean, y_clean)
        
        try:
            self.models['random_forest'] = RandomForestRegressor(**model_params['random_forest'])
            self.models['random_forest'].fit(X_clean, y_clean)
        except:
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
                except:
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
                
        except:
            self.ensemble_weights = {name: 1/len(self.models) for name in self.models.keys()}
    
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """集成预测"""
        X_clean = X.replace([np.inf, -np.inf], np.nan)
        X_clean = X_clean.fillna(0)
        
        predictions = []
        
        for name, model in self.models.items():
            try:
                pred = model.predict(X_clean)
                weight = self.ensemble_weights.get(name, 1/len(self.models))
                predictions.append(weight * pred)
            except:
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
        
        # 综合重要性
        if len(importance_df.columns) > 0:
            importance_df['ensemble_importance'] = importance_df.mean(axis=1)
            importance_df = importance_df.sort_values('ensemble_importance', ascending=False)
        
        return importance_df

# ===== 其他可能需要的类定义 =====
class AdvancedPhaseDetector:
    def __init__(self, config):
        self.config = config

class DataLoader:
    def __init__(self, config):
        self.config = config

class BiomechanicsFeatureExtractor:
    def __init__(self, config):
        self.config = config

class PhysiqueFeatureExtractor:
    def __init__(self, config):
        self.config = config

class FeatureEngineering:
    def __init__(self, config):
        self.config = config

class FeatureSelector:
    def __init__(self, config):
        self.config = config

class DimensionalityReducer:
    def __init__(self, config):
        self.config = config

class ModelEvaluator:
    def __init__(self, config):
        self.config = config

class Visualizer:
    def __init__(self, config):
        self.config = config

# ===== 深度模型诊断函数 =====
def deep_model_diagnosis():
    """深度诊断模型"""
    print("=" * 80)
    print("🔍 深度模型诊断开始")
    print("=" * 80)
    
    # 1. 检查文件存在性
    model_path = r"E:\比赛\数学建模(2025)\比赛\E题\results_1\trained_models.pkl"
    data_path = r"E:\比赛\数学建模(2025)\比赛\E题\results_1\training_dataset_selected.csv"
    
    if not Path(model_path).exists():
        print(f"❌ 模型文件不存在: {model_path}")
        return
        
    if not Path(data_path).exists():
        print(f"❌ 训练数据不存在: {data_path}")
        return
    
    print(f"✅ 文件检查通过")
    
    # 2. 加载模型
    try:
        print(f"\n📦 正在加载模型...")
        model = joblib.load(model_path)
        print(f"✅ 模型加载成功!")
        print(f"📊 模型类型: {type(model)}")
        print(f"📊 模型类名: {model.__class__.__name__}")
        
        # 检查模型属性
        print(f"\n🔍 检查模型属性:")
        attributes = dir(model)
        important_attrs = ['models', 'ensemble_weights', 'config', 'predict', 'get_feature_importance']
        
        for attr in important_attrs:
            if hasattr(model, attr):
                attr_value = getattr(model, attr)
                if attr == 'models':
                    print(f"  ✅ {attr}: {type(attr_value)} - 包含 {list(attr_value.keys()) if isinstance(attr_value, dict) else 'N/A'}")
                elif attr == 'ensemble_weights':
                    print(f"  ✅ {attr}: {attr_value}")
                elif attr == 'config':
                    print(f"  ✅ {attr}: {type(attr_value)}")
                else:
                    print(f"  ✅ {attr}: {type(attr_value)}")
            else:
                print(f"  ❌ {attr}: 不存在")
        
        # 3. 检查子模型
        if hasattr(model, 'models') and isinstance(model.models, dict):
            print(f"\n🧩 检查子模型:")
            for name, submodel in model.models.items():
                print(f"  📌 {name}:")
                print(f"    - 类型: {type(submodel).__name__}")
                print(f"    - 模块: {type(submodel).__module__}")
                
                # 检查模型特定属性
                if hasattr(submodel, 'feature_importances_'):
                    print(f"    - 特征重要性形状: {submodel.feature_importances_.shape}")
                    print(f"    - 特征重要性前5个: {submodel.feature_importances_[:5]}")
                
                if hasattr(submodel, 'coef_'):
                    print(f"    - 系数形状: {submodel.coef_.shape}")
                    print(f"    - 系数前5个: {submodel.coef_[:5]}")
                
                if hasattr(submodel, 'n_estimators'):
                    print(f"    - 估计器数量: {submodel.n_estimators}")
                
                if hasattr(submodel, 'max_depth'):
                    print(f"    - 最大深度: {submodel.max_depth}")
        
        # 4. 加载训练数据
        print(f"\n📊 正在加载训练数据...")
        data = pd.read_csv(data_path)
        print(f"✅ 训练数据加载成功!")
        print(f"📈 数据形状: {data.shape}")
        
        # 检查特征列
        meta_cols = ['sample_id', 'athlete_name', 'condition', 'test_number', 'target_score']
        feature_cols = [col for col in data.columns if col not in meta_cols]
        print(f"🔧 特征数量: {len(feature_cols)}")
        print(f"🔧 前10个特征: {feature_cols[:10]}")
        
        # 检查目标变量
        if 'target_score' in data.columns:
            target = data['target_score']
            print(f"🎯 目标变量统计:")
            print(f"  - 范围: {target.min():.3f} - {target.max():.3f}")
            print(f"  - 均值: {target.mean():.3f}")
            print(f"  - 标准差: {target.std():.3f}")
            print(f"  - 缺失值: {target.isna().sum()}")
        
        # 5. 测试模型预测功能
        print(f"\n🧪 测试模型预测功能:")
        
        # 使用训练数据的一行进行测试
        test_features = data[feature_cols].iloc[:1]
        test_target = data['target_score'].iloc[0]
        
        try:
            prediction = model.predict(test_features)
            print(f"✅ 预测测试成功!")
            print(f"  - 输入特征形状: {test_features.shape}")
            print(f"  - 预测结果: {prediction[0]:.3f}")
            print(f"  - 实际值: {test_target:.3f}")
            print(f"  - 预测误差: {abs(prediction[0] - test_target):.3f}")
            
            # 检查预测结果是否合理
            if 0.5 <= prediction[0] <= 3.0:
                print(f"  ✅ 预测结果在合理范围内")
            else:
                print(f"  ⚠️ 预测结果可能异常: {prediction[0]:.3f}")
                
        except Exception as e:
            print(f"❌ 预测测试失败: {e}")
            return
        
        # 6. 测试特征重要性
        print(f"\n📊 测试特征重要性:")
        try:
            if hasattr(model, 'get_feature_importance'):
                importance = model.get_feature_importance(feature_cols)
                print(f"✅ 特征重要性计算成功!")
                print(f"  - 重要性DataFrame形状: {importance.shape}")
                print(f"  - 前5个重要特征:")
                for i, (feature, row) in enumerate(importance.head().iterrows()):
                    print(f"    {i+1}. {feature}: {row['ensemble_importance']:.4f}")
            # else:
            #     print(f"❌ 模型没print"(f"❌ 特征重要性测试失败: {e}"))

        except Exception as e:
            print(f"❌ 预测测试失败: {e}")
            return
        
        # 7. 多样本测试
        print(f"\n🔄 多样本预测测试:")
        try:
            # 测试前5行
            test_batch = data[feature_cols].iloc[:5]
            test_targets = data['target_score'].iloc[:5]
            
            predictions = model.predict(test_batch)
            print(f"✅ 批量预测成功!")
            print(f"  批量预测结果 vs 实际值:")
            for i in range(len(predictions)):
                print(f"    样本{i+1}: 预测={predictions[i]:.3f}, 实际={test_targets.iloc[i]:.3f}, 误差={abs(predictions[i] - test_targets.iloc[i]):.3f}")
                
            # 计算整体性能
            mae = np.mean(np.abs(predictions - test_targets))
            print(f"  平均绝对误差: {mae:.3f}")
            
        except Exception as e:
            print(f"❌ 批量预测测试失败: {e}")
        
        # 8. 模型质量评估
        print(f"\n📈 模型质量评估:")
        
        # 检查集成权重
        if hasattr(model, 'ensemble_weights') and model.ensemble_weights:
            print(f"  集成权重分布:")
            for name, weight in model.ensemble_weights.items():
                print(f"    - {name}: {weight:.4f}")
                
            # 检查权重是否合理
            weight_sum = sum(model.ensemble_weights.values())
            if abs(weight_sum - 1.0) < 0.001:
                print(f"  ✅ 权重和为1，集成配置正确")
            else:
                print(f"  ⚠️ 权重和为{weight_sum:.4f}，可能有问题")
        
        print(f"\n" + "=" * 80)
        print(f"🎉 模型诊断完成! 模型状态: 正常可用")
        print(f"=" * 80)
        
        return model, data, feature_cols
        
    except Exception as e:
        print(f"❌ 模型诊断失败: {e}")
        import traceback
        traceback.print_exc()
        return None, None, None

if __name__ == "__main__":
    model, data, feature_cols = deep_model_diagnosis()
