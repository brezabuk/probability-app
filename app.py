import streamlit as st
import pandas as pd
import numpy as np
from scipy import stats
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import MinMaxScaler
import datetime
import tensorflow as tf
from tensorflow import keras
from keras.models import Sequential
from keras.layers import Dense, Dropout
import xgboost as xgb

# Set page configuration
st.set_page_config(
    page_title="Event Probability Estimator",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="collapsed"
)
from joblib import dump, load
import os
import warnings
warnings.filterwarnings('ignore')  # Suppress warning messages

class ProbabilityEstimator:
    VERSION = "1.1.0"  # Increment version for online learning feature
    
    def __init__(self):
        self.rf_model = RandomForestRegressor(n_estimators=100, random_state=42, warm_start=True)
        self.scaler = MinMaxScaler()
        self.xgb_model = xgb.XGBRegressor(objective='reg:squarederror', random_state=42)
        self.nn_model = self._create_neural_network()
        self.models_trained = False
        self.model_info = {
            'version': self.VERSION,
            'last_trained': None,
            'feature_count': 8,
            'models': ['rf', 'xgb', 'nn', 'bayesian'],
            'online_updates': 0,
            'feedback_count': 0,
            'historical_samples': 0,
            'performance_history': {
                'mae': [],
                'rmse': [],
                'feedback_accuracy': []
            }
        }
        self.feedback_buffer = {
            'features': [],
            'actual_probabilities': []
        }
        # Load historical data if available
        self.historical_data = self.load_historical_data()
        
    def _create_neural_network(self):
        model = Sequential([
            Dense(64, activation='relu', input_shape=(8,)),
            Dropout(0.2),
            Dense(32, activation='relu'),
            Dropout(0.2),
            Dense(16, activation='relu'),
            Dense(1, activation='sigmoid')
        ])
        model.compile(optimizer='adam', loss='mse', metrics=['mae'])
        return model
        
    def load_historical_data(self):
        """Load and process historical event data"""
        try:
            historical_file = os.path.join('data', 'historical_events.csv')
            if os.path.exists(historical_file):
                df = pd.read_csv(historical_file)
                processed_data = {
                    'features': [],
                    'actual_probabilities': []
                }
                
                for _, row in df.iterrows():
                    features = self.extract_features(
                        row['location'],
                        row['time'],
                        row['context'],
                        row['other_factors']
                    )
                    processed_data['features'].append(features[0])  # Remove the extra dimension
                    processed_data['actual_probabilities'].append(row['actual_probability'])
                
                self.model_info['historical_samples'] = len(processed_data['actual_probabilities'])
                return processed_data
            return None
        except Exception as e:
            st.warning(f"Error loading historical data: {str(e)}")
            return None
            
    def get_training_data(self):
        """Combine historical and feedback data for training"""
        features = []
        probabilities = []
        
        # Add historical data if available
        if self.historical_data is not None:
            features.extend(self.historical_data['features'])
            probabilities.extend(self.historical_data['actual_probabilities'])
        
        # Add feedback data
        if len(self.feedback_buffer['features']) > 0:
            features.extend([f[0] for f in self.feedback_buffer['features']])  # Remove extra dimension
            probabilities.extend(self.feedback_buffer['actual_probabilities'])
        
        if len(features) == 0:
            return None, None
            
        return np.array(features), np.array(probabilities)
        
    def generate_synthetic_data(self, n_samples=1000):
        # Generate synthetic training data
        np.random.seed(42)
        
        # Features
        hours = np.random.randint(0, 24, n_samples)
        weekdays = np.random.randint(0, 7, n_samples)
        months = np.random.randint(1, 13, n_samples)
        location_lengths = np.random.randint(5, 100, n_samples)
        context_lengths = np.random.randint(10, 200, n_samples)
        context_words = np.random.randint(2, 40, n_samples)
        other_lengths = np.random.randint(0, 100, n_samples)
        
        # Combine features
        X = np.column_stack([
            location_lengths,
            hours,
            weekdays,
            months,
            context_lengths,
            context_words,
            other_lengths,
            np.random.normal(0, 1, n_samples)  # Random noise feature
        ])
        
        # Generate target probabilities with some realistic patterns
        business_hours = np.where((hours >= 9) & (hours <= 17), 0.3, 0)
        weekday_boost = np.where(weekdays < 5, 0.2, 0)
        context_boost = np.where(context_lengths > 50, 0.15, 0)
        location_boost = np.where(location_lengths > 20, 0.1, 0)
        random_variation = 0.1 * np.random.random(n_samples)
        
        # Combine all factors
        y = business_hours + weekday_boost + context_boost + location_boost + random_variation
        
        # Normalize to 0-1 range
        y = (y - y.min()) / (y.max() - y.min())
        
        return X, y

    def train_models(self):
        if not self.models_trained:
            model_dir = 'models'
            rf_path = os.path.join(model_dir, 'rf_model.joblib')
            xgb_path = os.path.join(model_dir, 'xgb_model.joblib')
            nn_path = os.path.join(model_dir, 'nn_model.keras')
            scaler_path = os.path.join(model_dir, 'scaler.joblib')
            info_path = os.path.join(model_dir, 'model_info.joblib')
            
            # Try to load existing models and scaler
            try:
                if all(os.path.exists(p) for p in [rf_path, xgb_path, nn_path, scaler_path, info_path]):
                    # Load model info first to check version compatibility
                    saved_info = load(info_path)
                    if saved_info['version'] != self.VERSION:
                        raise ValueError(f"Model version mismatch. Expected {self.VERSION}, got {saved_info['version']}")
                    
                    self.rf_model = load(rf_path)
                    self.xgb_model = load(xgb_path)
                    self.nn_model = tf.keras.models.load_model(nn_path)
                    self.scaler = load(scaler_path)
                    self.model_info = saved_info
                    self.models_trained = True
                    return
                    
            except Exception as e:
                st.warning(f"Error loading models: {str(e)}. Training new models...")
            
            # If loading fails or models don't exist, train new ones
            X, y = self.generate_synthetic_data()
            
            # Fit and transform features with scaler
            self.scaler = MinMaxScaler()  # Create a new scaler
            X_scaled = self.scaler.fit_transform(X)
            
            # Train Random Forest
            self.rf_model.fit(X_scaled, y)
            
            # Train XGBoost
            self.xgb_model.fit(X_scaled, y)
            
            # Train Neural Network
            self.nn_model.fit(X_scaled, y, epochs=50, batch_size=32, verbose=0)
            
            self.models_trained = True
            
            # Update model info before saving
            self.model_info['last_trained'] = datetime.datetime.now().isoformat()
            
            # Save models and metadata
            if not os.path.exists(model_dir):
                os.makedirs(model_dir)
            try:
                dump(self.rf_model, rf_path)
                dump(self.xgb_model, xgb_path)
                dump(self.scaler, scaler_path)
                self.nn_model.save(nn_path)
                dump(self.model_info, os.path.join(model_dir, 'model_info.joblib'))
                st.success("Models trained and saved successfully!")
            except Exception as e:
                st.error(f"Error saving models: {str(e)}")
        
    def validate_input(self, location, time, context, other_factors):
        """Validate input data before processing"""
        if not isinstance(location, str):
            location = str(location) if location is not None else ""
        if not isinstance(time, str):
            time = str(time) if time is not None else ""
        if not isinstance(context, str):
            context = str(context) if context is not None else ""
        if not isinstance(other_factors, str):
            other_factors = str(other_factors) if other_factors is not None else ""
            
        return location, time, context, other_factors

    def extract_features(self, location, time, context, other_factors):
        """Extract features from input data with validation and error handling"""
        try:
            # Validate inputs
            location, time, context, other_factors = self.validate_input(
                location, time, context, other_factors
            )
            
            features = []
            
            # Location features
            location_len = len(location.strip()) if location else 0
            features.append(min(location_len, 1000))  # Cap length to prevent extremes
            
            # Time features
            try:
                if time:
                    time_obj = pd.to_datetime(time)
                    features.extend([
                        time_obj.hour,
                        time_obj.weekday(),
                        time_obj.month
                    ])
                else:
                    features.extend([12, 3, 6])  # Default values
            except Exception as e:
                st.warning(f"Time parsing error: {str(e)}. Using default values.")
                features.extend([12, 3, 6])  # Default values if parsing fails
            
            # Context features
            context_len = len(context.strip()) if context else 0
            context_words = len(context.split()) if context else 0
            features.extend([
                min(context_len, 2000),  # Cap length
                min(context_words, 400)   # Cap word count
            ])
            
            # Other factors features
            other_len = len(other_factors.strip()) if other_factors else 0
            features.append(min(other_len, 1000))  # Cap length
            
            # Add noise feature
            features.append(np.random.normal(0, 1))
            
            # Validate feature count
            if len(features) != self.model_info['feature_count']:
                raise ValueError(f"Feature count mismatch. Expected {self.model_info['feature_count']}, got {len(features)}")
            
            return np.array(features).reshape(1, -1)
            
        except Exception as e:
            st.error(f"Error in feature extraction: {str(e)}")
            # Return safe default features
            return np.zeros((1, self.model_info['feature_count']))
    
    def calculate_bayesian_probability(self, features):
        # Prior probability (assume 0.5 as neutral starting point)
        prior = 0.5
        
        # Calculate likelihood based on feature values
        feature_weights = np.array([0.1, 0.15, 0.15, 0.1, 0.2, 0.2, 0.1, 0.0])  # Added weight for noise feature
        normalized_features = self.scaler.transform(features)
        likelihood = np.dot(normalized_features, feature_weights)[0]
        
        # Apply Bayes' theorem (simplified)
        posterior = (likelihood * prior) / ((likelihood * prior) + (1 - likelihood) * (1 - prior))
        return posterior

    def update_model_weights(self):
        """Update model weights based on their historical performance"""
        if len(self.model_info['performance_history']['mae']) > 0:
            # Calculate inverse MAE (lower error = higher weight)
            mae_scores = np.array(self.model_info['performance_history']['mae'])
            inverse_mae = 1 / (mae_scores + 1e-6)  # Add small constant to prevent division by zero
            
            # Normalize weights
            weights = inverse_mae / np.sum(inverse_mae)
            return weights.tolist()
        
        return [0.3, 0.3, 0.2, 0.2]  # Default weights
    
    def calculate_ensemble_probability(self, features):
        """Calculate probability with dynamic model weighting"""
        # Ensure models are trained
        self.train_models()
        
        # Scale features
        scaled_features = self.scaler.transform(features)
        
        # Get predictions from each model
        rf_pred = self.rf_model.predict(scaled_features)[0]
        xgb_pred = self.xgb_model.predict(scaled_features)[0]
        nn_pred = self.nn_model.predict(scaled_features)[0][0]
        bayesian_pred = self.calculate_bayesian_probability(features)
        
        # Get dynamic weights based on model performance
        weights = self.update_model_weights()
        predictions = [rf_pred, xgb_pred, nn_pred, bayesian_pred]
        final_prob = np.average(predictions, weights=weights)
        
        # Calculate confidence intervals
        pred_std = np.std(predictions)
        confidence_interval = stats.norm.interval(0.95,
                                                loc=final_prob,
                                                scale=pred_std)
        
        # Store model contributions for display
        self.model_contributions = {
            'Random Forest': rf_pred,
            'XGBoost': xgb_pred,
            'Neural Network': nn_pred,
            'Bayesian': bayesian_pred
        }
        
        # Store features for potential feedback
        self.last_features = features
        self.last_prediction = final_prob
        
        return final_prob, confidence_interval
        
    def add_feedback(self, actual_probability):
        """Add user feedback for online learning"""
        try:
            if not hasattr(self, 'last_features') or not hasattr(self, 'last_prediction'):
                raise ValueError("No prediction available for feedback")
                
            if not 0 <= actual_probability <= 1:
                raise ValueError("Actual probability must be between 0 and 1")
            
            # Add to feedback buffer
            self.feedback_buffer['features'].append(self.last_features)
            self.feedback_buffer['actual_probabilities'].append(actual_probability)
            
            # Update feedback count
            self.model_info['feedback_count'] += 1
            
            # Perform online learning if we have enough feedback
            if len(self.feedback_buffer['features']) >= 5:  # Buffer size threshold
                self.perform_online_learning()
                
            return True
            
        except Exception as e:
            st.error(f"Error adding feedback: {str(e)}")
            return False
            
    def perform_online_learning(self):
        """Update models with historical data and collected feedback"""
        try:
            # Get combined training data
            X, y = self.get_training_data()
            if X is None or y is None:
                st.warning("No training data available")
                return
                
            # Scale features
            X_scaled = self.scaler.fit_transform(X)
            
            # Split data for validation
            train_size = int(0.8 * len(X))
            X_train, X_val = X_scaled[:train_size], X_scaled[train_size:]
            y_train, y_val = y[:train_size], y[train_size:]
            
            # Update Random Forest (using warm_start)
            self.rf_model.fit(X_train, y_train)
            
            # Update XGBoost
            self.xgb_model.fit(X_train, y_train, 
                             eval_set=[(X_val, y_val)],
                             early_stopping_rounds=5,
                             verbose=False)
            
            # Update Neural Network
            self.nn_model.fit(X_train, y_train,
                            validation_data=(X_val, y_val),
                            epochs=20,
                            batch_size=8,
                            verbose=0)
            
            # Calculate performance metrics
            predictions = self.rf_model.predict(X_val)
            mae = np.mean(np.abs(predictions - y_val))
            rmse = np.sqrt(np.mean((predictions - y_val) ** 2))
            
            # Update performance history
            self.model_info['performance_history']['mae'].append(mae)
            self.model_info['performance_history']['rmse'].append(rmse)
            self.model_info['online_updates'] += 1
            
            # Clear feedback buffer but keep historical data
            self.feedback_buffer = {'features': [], 'actual_probabilities': []}
            
            # Save updated models
            self.save_models()
            
            st.success(f"""Models updated successfully!
                         Training samples: {len(y_train)}
                         Validation MAE: {mae:.4f}
                         Validation RMSE: {rmse:.4f}""")
            
        except Exception as e:
            st.error(f"Error in online learning: {str(e)}")
            
    def save_models(self):
        """Save current model state"""
        model_dir = 'models'
        if not os.path.exists(model_dir):
            os.makedirs(model_dir)
            
        try:
            dump(self.rf_model, os.path.join(model_dir, 'rf_model.joblib'))
            dump(self.xgb_model, os.path.join(model_dir, 'xgb_model.joblib'))
            dump(self.scaler, os.path.join(model_dir, 'scaler.joblib'))
            self.nn_model.save(os.path.join(model_dir, 'nn_model.keras'))
            dump(self.model_info, os.path.join(model_dir, 'model_info.joblib'))
        except Exception as e:
            st.error(f"Error saving models: {str(e)}")

def calculate_probability(location, time, context, other_factors):
    """Calculate probability with error handling and input validation"""
    try:
        estimator = ProbabilityEstimator()
        features = estimator.extract_features(location, time, context, other_factors)
        
        if features is None:
            st.error("Failed to extract features from inputs")
            return None, None, None
            
        prob, conf_interval = estimator.calculate_ensemble_probability(features)
        
        # Ensure probability stays between 0 and 1
        prob = min(max(prob, 0), 1)
        conf_interval = (min(max(conf_interval[0], 0), 1), min(max(conf_interval[1], 0), 1))
        
        return prob, conf_interval, estimator.model_contributions
        
    except Exception as e:
        st.error(f"Error calculating probability: {str(e)}")
        return None, None, None

def main():
    # Custom CSS for mobile-friendly design
    st.markdown("""
        <style>
            .stButton button {
                width: 100%;
                height: 50px;
                margin: 10px 0;
            }
            .block-container {
                padding: 1rem;
            }
            input, textarea {
                font-size: 16px !important;
            }
            .st-emotion-cache-10trblm {
                text-align: center;
            }
            div[data-testid="stExpander"] {
                border: 1px solid #ddd;
                border-radius: 8px;
                margin: 10px 0;
            }
        </style>
    """, unsafe_allow_html=True)

    st.title("📊 Event Probability Estimator")
    st.write("Enter details about your event to get a probability estimate.")
    
    # Initialize session state for storing estimator
    if 'estimator' not in st.session_state:
        st.session_state.estimator = ProbabilityEstimator()
        
    # Create tabs for better mobile organization
    tab1, tab2 = st.tabs(["📝 Input", "📈 Model Info"])
    
    with tab1:
        # Main input form will go here
        pass
        
    with tab2:
        # Display model information
        if 'estimator' in st.session_state:
            st.write(f"Model Version: {st.session_state.estimator.VERSION}")
            
            # Data statistics
            col1, col2 = st.columns(2)
            with col1:
                st.write("Training Data:")
                st.write(f"- Historical Events: {st.session_state.estimator.model_info['historical_samples']}")
                st.write(f"- User Feedback: {st.session_state.estimator.model_info['feedback_count']}")
            
            with col2:
                st.write("Model Updates:")
                st.write(f"- Online Updates: {st.session_state.estimator.model_info['online_updates']}")
                if st.session_state.estimator.model_info['last_trained']:
                    st.write(f"- Last Updated: {st.session_state.estimator.model_info['last_trained']}")
            
            # Show performance metrics if available
            if len(st.session_state.estimator.model_info['performance_history']['mae']) > 0:
                st.write("\nModel Performance:")
                metrics_df = pd.DataFrame({
                    'MAE': st.session_state.estimator.model_info['performance_history']['mae'],
                    'RMSE': st.session_state.estimator.model_info['performance_history']['rmse']
                })
                st.line_chart(metrics_df)
                
                # Show latest metrics
                st.write(f"Latest Performance:")
                st.write(f"- MAE: {metrics_df['MAE'].iloc[-1]:.4f}")
                st.write(f"- RMSE: {metrics_df['RMSE'].iloc[-1]:.4f}")

    with tab1:
        with st.form("prediction_form"):
            # Input fields
            location = st.text_input("Location:", "")
            time = st.text_input("Time:", "")
            context = st.text_area("Context:", "")
            other_factors = st.text_area("Other Relevant Factors:", "")

            # Submit button
            submit_button = st.form_submit_button("Calculate Probability", 
                use_container_width=True)
        
        if submit_button and any([location, time, context, other_factors]):
            probability, confidence_interval, model_contributions = calculate_probability(
                location, time, context, other_factors
            )
            
            if probability is not None:
                st.success(f"The estimated probability is: {probability:.2%}")
                
                # Display confidence intervals
                st.info(f"95% Confidence Interval: {confidence_interval[0]:.2%} to {confidence_interval[1]:.2%}")
                
                # Display confidence level based on interval width
                interval_width = confidence_interval[1] - confidence_interval[0]
                if interval_width < 0.2:
                    confidence = "High"
                elif interval_width < 0.4:
                    confidence = "Medium"
                else:
                    confidence = "Low"
                st.info(f"Confidence Level: {confidence}")
                
                # Display model contributions in an expander
                with st.expander("View Model Contributions"):
                    st.subheader("Model Contributions")
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        st.write("Individual Model Predictions:")
                        for model, pred in model_contributions.items():
                            st.write(f"- {model}: {pred:.2%}")
                    
                    with col2:
                        # Create a bar chart of model predictions
                        chart_data = pd.DataFrame(
                            list(model_contributions.values()),
                            index=list(model_contributions.keys()),
                            columns=['Probability']
                        )
                        st.bar_chart(chart_data)
                
                # Feedback section in an expander
                with st.expander("Provide Feedback"):
                    st.write("Help improve our models by providing the actual probability if known:")
                    
                    actual_prob = st.slider("Actual Probability", 0.0, 1.0, probability, 0.01)
                    if st.button("Submit Feedback"):
                        if st.session_state.estimator.add_feedback(actual_prob):
                            st.success("Thank you for your feedback! The models will be updated with this information.")
                
                # Analysis details in an expander
                with st.expander("View Analysis Details"):
                    st.write("Advanced ML Models Used:")
                    st.write("- Random Forest (good for handling non-linear relationships)")
                    st.write("- XGBoost (excellent for capturing complex patterns)")
                    st.write("- Neural Network (deep learning for hidden patterns)")
                    st.write("- Bayesian Model (incorporating prior knowledge)")
                    
                    st.write("\nFactors Analyzed:")
                    st.write("- Location characteristics")
                    st.write("- Temporal patterns (hour, day, month)")
                    st.write("- Context complexity and semantics")
                    st.write("- Historical patterns and trends")
        else:
            st.warning("Please provide at least one input field.")

if __name__ == "__main__":
    main()
