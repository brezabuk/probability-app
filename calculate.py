import numpy as np

def calculate_probability(location, time, context, other_factors):
    """
    Calculate event probability using multiple models and return ensemble prediction
    """
    # For demonstration, we'll use a simple probabilistic model
    # In a real application, this would use the ML models loaded in ProbabilityEstimator
    
    base_probability = 0.7  # Base probability
    
    # Location factor (example: certain locations might be more favorable)
    location_factor = np.random.uniform(-0.1, 0.1)
    
    # Time factor (example: certain times might be more favorable)
    time_factor = np.random.uniform(-0.1, 0.1)
    
    # Context factor (example: larger events might have different probabilities)
    context_factor = np.random.uniform(-0.1, 0.1)
    
    # Other factors
    other_factor = np.random.uniform(-0.1, 0.1)
    
    # Calculate final probability
    probability = base_probability + location_factor + time_factor + context_factor + other_factor
    probability = max(0.0, min(1.0, probability))  # Clamp between 0 and 1
    
    # Generate confidence interval (95%)
    confidence_width = np.random.uniform(0.1, 0.3)
    confidence_interval = [
        max(0.0, probability - confidence_width/2),
        min(1.0, probability + confidence_width/2)
    ]
    
    # Model contributions (simulated)
    model_contributions = {
        'Neural Network': probability * np.random.uniform(0.9, 1.1),
        'Random Forest': probability * np.random.uniform(0.9, 1.1),
        'XGBoost': probability * np.random.uniform(0.9, 1.1)
    }
    
    return probability, confidence_interval, model_contributions
