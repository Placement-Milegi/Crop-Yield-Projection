"""
Stage 4: Model Evaluation
This script evaluates all trained models and generates performance metrics and visualizations.
"""

import pandas as pd
import numpy as np
import pickle
import json
import os
import logging
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# Setup logging
os.makedirs('Logs', exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('Logs/04_evaluate.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# Set style for plots
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 8)


def load_data():
    """Load test data"""
    logger.info("Loading test data...")
    
    X_test = pd.read_csv('Data/Test/X_test.csv')
    y_test = pd.read_csv('Data/Test/y_test.csv').values.ravel()
    
    logger.info(f"X_test shape: {X_test.shape}")
    logger.info(f"y_test shape: {y_test.shape}")
    
    return X_test, y_test


def load_model(model_name):
    """
    Load a trained model
    
    Args:
        model_name: Name of the model file (without .pkl extension)
        
    Returns:
        Loaded model
    """
    file_path = f'Models/{model_name}.pkl'
    
    with open(file_path, 'rb') as f:
        model = pickle.load(f)
    
    logger.info(f"Model loaded: {model_name}")
    
    return model


def evaluate_model(model, X_test, y_test, model_name):
    """
    Evaluate a single model
    
    Args:
        model: Trained model
        X_test: Test features
        y_test: Test target
        model_name: Name of the model
        
    Returns:
        Dictionary with evaluation metrics
    """
    logger.info(f"Evaluating {model_name}...")
    
    # Make predictions
    y_pred = model.predict(X_test)
    
    # Calculate metrics
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    
    metrics = {
        'RMSE': float(rmse),
        'MAE': float(mae),
        'R2_Score': float(r2)
    }
    
    logger.info(f"\n{model_name} Results:")
    logger.info(f"  RMSE: {rmse:.4f}")
    logger.info(f"  MAE: {mae:.4f}")
    logger.info(f"  R2 Score: {r2:.4f}")
    
    return metrics


def create_performance_visualizations(performance_df, output_path):
    """
    Create performance comparison visualizations
    
    Args:
        performance_df: DataFrame with model performance metrics
        output_path: Path to save the plot
    """
    logger.info("Creating performance visualizations...")
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # R2 Score comparison
    axes[0, 0].bar(performance_df.index, performance_df['R2_Score'], color='skyblue', edgecolor='black')
    axes[0, 0].set_xlabel('Model', fontsize=12, fontweight='bold')
    axes[0, 0].set_ylabel('R2 Score', fontsize=12, fontweight='bold')
    axes[0, 0].set_title('Model Performance - R2 Score', fontsize=14, fontweight='bold')
    axes[0, 0].tick_params(axis='x', rotation=45)
    axes[0, 0].grid(axis='y', alpha=0.3)
    
    # RMSE comparison
    axes[0, 1].bar(performance_df.index, performance_df['RMSE'], color='salmon', edgecolor='black')
    axes[0, 1].set_xlabel('Model', fontsize=12, fontweight='bold')
    axes[0, 1].set_ylabel('RMSE', fontsize=12, fontweight='bold')
    axes[0, 1].set_title('Model Performance - RMSE', fontsize=14, fontweight='bold')
    axes[0, 1].tick_params(axis='x', rotation=45)
    axes[0, 1].grid(axis='y', alpha=0.3)
    
    # MAE comparison
    axes[1, 0].bar(performance_df.index, performance_df['MAE'], color='lightgreen', edgecolor='black')
    axes[1, 0].set_xlabel('Model', fontsize=12, fontweight='bold')
    axes[1, 0].set_ylabel('MAE', fontsize=12, fontweight='bold')
    axes[1, 0].set_title('Model Performance - MAE', fontsize=14, fontweight='bold')
    axes[1, 0].tick_params(axis='x', rotation=45)
    axes[1, 0].grid(axis='y', alpha=0.3)
    
    # Overall comparison heatmap
    normalized_df = performance_df.copy()
    # Normalize RMSE and MAE (lower is better, so invert)
    normalized_df['RMSE'] = 1 - (normalized_df['RMSE'] / normalized_df['RMSE'].max())
    normalized_df['MAE'] = 1 - (normalized_df['MAE'] / normalized_df['MAE'].max())
    
    sns.heatmap(normalized_df.T, annot=True, fmt='.3f', cmap='YlGnBu', 
                ax=axes[1, 1], cbar_kws={'label': 'Normalized Score'})
    axes[1, 1].set_title('Normalized Performance Heatmap', fontsize=14, fontweight='bold')
    axes[1, 1].set_xlabel('Model', fontsize=12, fontweight='bold')
    axes[1, 1].set_ylabel('Metric', fontsize=12, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    logger.info(f"Performance plots saved: {output_path}")
    plt.close()


def main():
    """Main execution function"""
    logger.info("=" * 50)
    logger.info("STAGE 4: MODEL EVALUATION")
    logger.info("=" * 50)
    
    # Create output directories
    os.makedirs('Reports', exist_ok=True)
    
    # Load test data
    X_test, y_test = load_data()
    
    # Define models to evaluate
    model_names = ['linear_regression', 'ridge', 'random_forest', 'gradient_boosting']
    
    # Evaluate all models
    results = {}
    
    for model_name in model_names:
        # Load model
        model = load_model(model_name)
        
        # Evaluate model
        metrics = evaluate_model(model, X_test, y_test, model_name)
        results[model_name] = metrics
    
    # Save metrics as JSON
    metrics_path = 'Reports/model_metrics.json'
    with open(metrics_path, 'w') as f:
        json.dump(results, f, indent=4)
    logger.info(f"\nMetrics saved: {metrics_path}")
    
    # Create performance DataFrame
    performance_df = pd.DataFrame(results).T
    
    # Save performance CSV
    performance_csv_path = 'Reports/performance.csv'
    performance_df.to_csv(performance_csv_path)
    logger.info(f"Performance CSV saved: {performance_csv_path}")
    
    # Create visualizations
    plots_path = 'Reports/performance_plots.png'
    create_performance_visualizations(performance_df, plots_path)
    
    # Display summary
    logger.info("\n" + "=" * 50)
    logger.info("PERFORMANCE SUMMARY")
    logger.info("=" * 50)
    logger.info(f"\n{performance_df.to_string()}")
    
    # Find best model
    best_model = performance_df['R2_Score'].idxmax()
    logger.info(f"\nBest Model (by R2 Score): {best_model}")
    logger.info(f"R2 Score: {performance_df.loc[best_model, 'R2_Score']:.4f}")
    
    logger.info("\nStage 4 completed successfully!")
    return True


if __name__ == "__main__":
    main()
