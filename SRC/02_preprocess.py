"""
Stage 2: Data Preprocessing
This script handles data preprocessing, train-test split, and feature scaling.
"""

import pandas as pd
import numpy as np
import yaml
import pickle
import os
import logging
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, MinMaxScaler

# Setup logging
os.makedirs('Logs', exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('Logs/02_preprocess.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


def load_params():
    """Load parameters from params.yaml"""
    with open('params.yaml', 'r') as f:
        params = yaml.safe_load(f)
    return params


def load_data(file_path):
    """Load data from CSV file"""
    logger.info(f"Loading data from {file_path}")
    df = pd.read_csv(file_path)
    logger.info(f"Data loaded. Shape: {df.shape}")
    return df


def check_data_quality(df):
    """Check data quality and log statistics"""
    logger.info("\n=== Data Quality Check ===")
    logger.info(f"Missing values:\n{df.isnull().sum()}")
    logger.info(f"\nData types:\n{df.dtypes}")
    logger.info(f"\nBasic statistics:\n{df.describe()}")


def split_features_target(df, target_column='Crop_Yield_ton_per_hectare'):
    """
    Split dataset into features and target
    
    Args:
        df: Input DataFrame
        target_column: Name of the target column
        
    Returns:
        X, y: Features and target
    """
    logger.info(f"Splitting features and target. Target column: {target_column}")
    
    X = df.drop(target_column, axis=1)
    y = df[target_column]
    
    logger.info(f"Features shape: {X.shape}")
    logger.info(f"Target shape: {y.shape}")
    
    return X, y


def split_train_test(X, y, test_size, random_state):
    """
    Split data into train and test sets
    
    Args:
        X: Features
        y: Target
        test_size: Proportion of test set
        random_state: Random seed
        
    Returns:
        X_train, X_test, y_train, y_test
    """
    logger.info(f"Splitting data. Test size: {test_size}, Random state: {random_state}")
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, 
        test_size=test_size, 
        random_state=random_state
    )
    
    logger.info(f"Training set size: {len(X_train)}")
    logger.info(f"Test set size: {len(X_test)}")
    
    return X_train, X_test, y_train, y_test


def scale_features(X_train, X_test, method='standard'):
    """
    Scale features using specified method
    
    Args:
        X_train: Training features
        X_test: Test features
        method: Scaling method ('standard' or 'minmax')
        
    Returns:
        X_train_scaled, X_test_scaled, scaler
    """
    logger.info(f"Scaling features using {method} scaler")
    
    if method == 'standard':
        scaler = StandardScaler()
    elif method == 'minmax':
        scaler = MinMaxScaler()
    else:
        raise ValueError(f"Unknown scaling method: {method}")
    
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Convert back to DataFrame to preserve column names
    X_train_scaled = pd.DataFrame(X_train_scaled, columns=X_train.columns)
    X_test_scaled = pd.DataFrame(X_test_scaled, columns=X_test.columns)
    
    logger.info("Scaling completed successfully")
    
    return X_train_scaled, X_test_scaled, scaler


def save_data(X_train, X_test, y_train, y_test, scaler):
    """Save preprocessed data and scaler"""
    logger.info("Saving preprocessed data and scaler...")
    
    # Create directories
    os.makedirs('Data/Train', exist_ok=True)
    os.makedirs('Data/Test', exist_ok=True)
    os.makedirs('Models', exist_ok=True)
    
    # Save data
    X_train.to_csv('Data/Train/X_train.csv', index=False)
    X_test.to_csv('Data/Test/X_test.csv', index=False)
    y_train.to_csv('Data/Train/y_train.csv', index=False, header=['Crop_Yield_ton_per_hectare'])
    y_test.to_csv('Data/Test/y_test.csv', index=False, header=['Crop_Yield_ton_per_hectare'])
    
    # Save scaler
    with open('Models/scaler.pkl', 'wb') as f:
        pickle.dump(scaler, f)
    
    logger.info("All data and scaler saved successfully")


def main():
    """Main execution function"""
    logger.info("=" * 50)
    logger.info("STAGE 2: DATA PREPROCESSING")
    logger.info("=" * 50)
    
    # Load parameters
    params = load_params()
    test_size = params['data']['test_size']
    random_state = params['data']['random_state']
    scaling_method = params['preprocessing']['scaling_method']
    
    # Load data
    df = load_data('Data/raw_data.csv')
    
    # Check data quality
    check_data_quality(df)
    
    # Split features and target
    X, y = split_features_target(df)
    
    # Split train-test
    X_train, X_test, y_train, y_test = split_train_test(X, y, test_size, random_state)
    
    # Scale features
    X_train_scaled, X_test_scaled, scaler = scale_features(X_train, X_test, scaling_method)
    
    # Save all outputs
    save_data(X_train_scaled, X_test_scaled, y_train, y_test, scaler)
    
    logger.info("Stage 2 completed successfully!")
    return True


if __name__ == "__main__":
    main()
