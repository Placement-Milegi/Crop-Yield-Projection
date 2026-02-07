"""
Stage 3: Model Training
This script trains multiple models on the preprocessed data.
"""

import pandas as pd
import yaml
import pickle
import os
import logging
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor

# Setup logging
os.makedirs('Logs', exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('Logs/03_train.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


def load_params():
    """Load parameters from params.yaml"""
    with open('params.yaml', 'r') as f:
        params = yaml.safe_load(f)
    return params


def load_data():
    """Load training data"""
    logger.info("Loading training data...")
    
    X_train = pd.read_csv('Data/Train/X_train.csv')
    y_train = pd.read_csv('Data/Train/y_train.csv').values.ravel()
    
    logger.info(f"X_train shape: {X_train.shape}")
    logger.info(f"y_train shape: {y_train.shape}")
    
    return X_train, y_train


def initialize_models(params):
    """
    Initialize all models with parameters
    
    Args:
        params: Parameters dictionary
        
    Returns:
        Dictionary of model instances
    """
    logger.info("Initializing models...")
    
    models = {
        'linear_regression': LinearRegression(),
        'ridge': Ridge(alpha=params['training']['ridge']['alpha']),
        'random_forest': RandomForestRegressor(
            n_estimators=params['training']['random_forest']['n_estimators'],
            random_state=params['training']['random_forest']['random_state'],
            n_jobs=-1
        ),
        'gradient_boosting': GradientBoostingRegressor(
            n_estimators=params['training']['gradient_boosting']['n_estimators'],
            random_state=params['training']['gradient_boosting']['random_state']
        )
    }
    
    logger.info(f"Initialized {len(models)} models: {list(models.keys())}")
    
    return models


def train_model(model, X_train, y_train, model_name):
    """
    Train a single model
    
    Args:
        model: Model instance
        X_train: Training features
        y_train: Training target
        model_name: Name of the model
        
    Returns:
        Trained model
    """
    logger.info(f"Training {model_name}...")
    
    try:
        model.fit(X_train, y_train)
        logger.info(f"{model_name} training completed successfully")
        return model
    
    except Exception as e:
        logger.error(f"Error training {model_name}: {str(e)}")
        raise


def save_model(model, model_name):
    """
    Save trained model to disk
    
    Args:
        model: Trained model
        model_name: Name of the model
    """
    os.makedirs('Models', exist_ok=True)
    
    file_path = f'Models/{model_name}.pkl'
    
    with open(file_path, 'wb') as f:
        pickle.dump(model, f)
    
    logger.info(f"Model saved: {file_path}")


def main():
    """Main execution function"""
    logger.info("=" * 50)
    logger.info("STAGE 3: MODEL TRAINING")
    logger.info("=" * 50)
    
    # Load parameters
    params = load_params()
    
    # Load training data
    X_train, y_train = load_data()
    
    # Initialize models
    models = initialize_models(params)
    
    # Train and save each model
    trained_models = {}
    
    for model_name, model in models.items():
        # Train model
        trained_model = train_model(model, X_train, y_train, model_name)
        trained_models[model_name] = trained_model
        
        # Save model
        save_model(trained_model, model_name)
    
    logger.info(f"\nAll {len(trained_models)} models trained and saved successfully!")
    logger.info("Stage 3 completed successfully!")
    return True


if __name__ == "__main__":
    main()
