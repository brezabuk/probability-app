import numpy as np
import joblib
from pathlib import Path

class ProbabilityEstimator:
    VERSION = "1.0.0"

    def __init__(self):
        self.model_info = {
            'historical_samples': 30,
            'feedback_count': 0,
            'online_updates': 0,
            'performance_history': {
                'mae': [],
                'rmse': []
            }
        }
        
        # Initialize empty models
        self.models = {}
        self.scaler = None
        
        try:
            # Load pre-trained models
            models_dir = Path('models')
            if models_dir.exists():
                # Try loading each model separately
                model_files = {
                    'neural_network': 'nn_model.keras',
                    'random_forest': 'rf_model.joblib',
                    'xgboost': 'xgb_model.joblib'
                }
                
                for model_name, file_name in model_files.items():
                    try:
                        model_path = models_dir / file_name
                        if model_path.exists():
                            self.models[model_name] = joblib.load(model_path)
                    except Exception as e:
                        print(f"Warning: Could not load {model_name} model: {e}")
                
                try:
                    scaler_path = models_dir / 'scaler.joblib'
                    if scaler_path.exists():
                        self.scaler = joblib.load(scaler_path)
                except Exception as e:
                    print(f"Warning: Could not load scaler: {e}")
        except Exception as e:
            print(f"Warning: Error accessing models directory: {e}")
    
    def add_feedback(self, actual_probability):
        """Add user feedback and update models if needed"""
        # Update feedback count
        self.model_info['feedback_count'] += 1
        
        # Simple online learning trigger (every 5 feedbacks)
        if self.model_info['feedback_count'] % 5 == 0:
            self._update_models()
            self.model_info['online_updates'] += 1
        
        return True
    
    def _update_models(self):
        """Update models with new feedback data"""
        # Here you would implement the actual model update logic
        # For now, we'll just simulate performance metrics
        self.model_info['performance_history']['mae'].append(
            np.random.uniform(0.05, 0.15)
        )
        self.model_info['performance_history']['rmse'].append(
            np.random.uniform(0.08, 0.20)
        )
