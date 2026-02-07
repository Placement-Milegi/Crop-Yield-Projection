"""
Stage 1: Load Data
This script loads the raw crop yield dataset and saves it for further processing.
"""

import pandas as pd
import yaml
import os
import logging
from pathlib import Path

# Setup logging
os.makedirs('Logs', exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('Logs/01_load_data.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


def load_params():
    """Load parameters from params.yaml"""
    with open('params.yaml', 'r') as f:
        params = yaml.safe_load(f)
    return params


def load_data(source_path):
    """
    Load the crop yield dataset
    
    Args:
        source_path: Path to the CSV file
        
    Returns:
        DataFrame: Loaded dataset
    """
    logger.info(f"Loading data from {source_path}")
    
    try:
        df = pd.read_csv(source_path)
        logger.info(f"Data loaded successfully. Shape: {df.shape}")
        logger.info(f"Columns: {list(df.columns)}")
        
        # Basic data info
        logger.info(f"\nData Info:")
        logger.info(f"Total records: {len(df)}")
        logger.info(f"Total features: {len(df.columns)}")
        logger.info(f"Missing values: {df.isnull().sum().sum()}")
        
        return df
    
    except Exception as e:
        logger.error(f"Error loading data: {str(e)}")
        raise


def save_data(df, output_path):
    """
    Save the loaded data
    
    Args:
        df: DataFrame to save
        output_path: Path to save the data
    """
    logger.info(f"Saving data to {output_path}")
    
    # Create directory if it doesn't exist
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    df.to_csv(output_path, index=False)
    logger.info("Data saved successfully")


def main():
    """Main execution function"""
    logger.info("=" * 50)
    logger.info("STAGE 1: DATA LOADING")
    logger.info("=" * 50)
    
    # Load parameters
    params = load_params()
    source_path = params['data']['source']
    
    # Load data
    df = load_data(source_path)
    
    # Save raw data
    output_path = 'Data/raw_data.csv'
    save_data(df, output_path)
    
    logger.info("Stage 1 completed successfully!")
    return True


if __name__ == "__main__":
    main()
