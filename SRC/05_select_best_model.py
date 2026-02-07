"""
Stage 5: Select Best Model
This script selects the best performing model and saves it as the final model.
"""

import pandas as pd
import pickle
import shutil
import os
import logging

# Setup logging
os.makedirs('Logs', exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('Logs/05_select_best_model.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


def load_performance_data():
    """Load performance metrics from CSV"""
    logger.info("Loading performance data...")
    
    performance_df = pd.read_csv('Reports/performance.csv', index_col=0)
    logger.info(f"\nPerformance Data:\n{performance_df}")
    
    return performance_df


def select_best_model(performance_df, metric='R2_Score'):
    """
    Select the best model based on specified metric
    
    Args:
        performance_df: DataFrame with model performance
        metric: Metric to use for selection (default: R2_Score)
        
    Returns:
        Name of the best model
    """
    logger.info(f"Selecting best model based on {metric}...")
    
    if metric in ['R2_Score']:
        # Higher is better
        best_model = performance_df[metric].idxmax()
    elif metric in ['RMSE', 'MAE']:
        # Lower is better
        best_model = performance_df[metric].idxmin()
    else:
        raise ValueError(f"Unknown metric: {metric}")
    
    best_score = performance_df.loc[best_model, metric]
    
    logger.info(f"\nBest Model: {best_model}")
    logger.info(f"{metric}: {best_score:.4f}")
    
    return best_model


def copy_best_model(best_model_name):
    """
    Copy the best model to best_model.pkl
    
    Args:
        best_model_name: Name of the best model
    """
    source_path = f'Models/{best_model_name}.pkl'
    dest_path = 'Models/best_model.pkl'
    
    logger.info(f"Copying {source_path} to {dest_path}...")
    
    # Load the best model
    with open(source_path, 'rb') as f:
        best_model = pickle.load(f)
    
    # Save as best_model.pkl
    with open(dest_path, 'wb') as f:
        pickle.dump(best_model, f)
    
    logger.info("Best model saved successfully!")


def generate_model_card(best_model_name, performance_df):
    """
    Generate a model card with information about the best model
    
    Args:
        best_model_name: Name of the best model
        performance_df: DataFrame with performance metrics
    """
    logger.info("Generating model card...")
    
    model_card = f"""
{'='*60}
MODEL CARD - CROP YIELD PREDICTION
{'='*60}

Model Name: {best_model_name}
Selection Date: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}

PERFORMANCE METRICS:
-------------------
R2 Score: {performance_df.loc[best_model_name, 'R2_Score']:.4f}
RMSE: {performance_df.loc[best_model_name, 'RMSE']:.4f}
MAE: {performance_df.loc[best_model_name, 'MAE']:.4f}

ALL MODELS COMPARISON:
---------------------
{performance_df.to_string()}

MODEL DESCRIPTION:
-----------------
This model was selected as the best performer for crop yield prediction
based on the highest R2 Score among all evaluated models.

USAGE:
------
1. Load the model: 
   with open('Models/best_model.pkl', 'rb') as f:
       model = pickle.load(f)

2. Load the scaler:
   with open('Models/scaler.pkl', 'rb') as f:
       scaler = pickle.load(f)

3. Make predictions:
   X_scaled = scaler.transform(X)
   predictions = model.predict(X_scaled)

{'='*60}
"""
    
    # Save model card
    card_path = 'Reports/MODEL_CARD.txt'
    with open(card_path, 'w') as f:
        f.write(model_card)
    
    logger.info(f"Model card saved: {card_path}")
    print(model_card)


def main():
    """Main execution function"""
    logger.info("=" * 50)
    logger.info("STAGE 5: SELECT BEST MODEL")
    logger.info("=" * 50)
    
    # Load performance data
    performance_df = load_performance_data()
    
    # Select best model
    best_model_name = select_best_model(performance_df, metric='R2_Score')
    
    # Copy best model
    copy_best_model(best_model_name)
    
    # Generate model card
    generate_model_card(best_model_name, performance_df)
    
    logger.info("\nStage 5 completed successfully!")
    logger.info(f"Best model '{best_model_name}' is ready for deployment!")
    return True


if __name__ == "__main__":
    main()
