"""
Demo Script - Crop Yield MLOps Pipeline
This script demonstrates how to use the trained model for predictions.
"""

import pandas as pd
import pickle
import numpy as np
import os


def load_model_and_scaler():
    """Load the best model and scaler"""
    print("Loading best model and scaler...")
    
    with open('Models/best_model.pkl', 'rb') as f:
        model = pickle.load(f)
    
    with open('Models/scaler.pkl', 'rb') as f:
        scaler = pickle.load(f)
    
    print("✓ Model and scaler loaded successfully")
    return model, scaler


def create_sample_data():
    """Create sample data for prediction"""
    print("\nCreating sample input data...")
    
    # Load original data to get feature names
    df = pd.read_csv('Data/crop_yield_processed.csv')
    feature_columns = df.drop('Crop_Yield_ton_per_hectare', axis=1).columns
    
    # Create sample data (using mean values as base)
    sample_data = pd.DataFrame([
        {
            'N': 100,
            'P': 50,
            'K': 60,
            'Soil_pH': 6.5,
            'Soil_Moisture': 40.0,
            'Soil_Type': 2,
            'Organic_Carbon': 0.8,
            'Temperature': 25.0,
            'Humidity': 60.0,
            'Rainfall': 1500.0,
            'Sunlight_Hours': 8.0,
            'Wind_Speed': 10.0,
            'Region': 1,
            'Altitude': 500,
            'Season': 1,
            'Crop_Type': 2,
            'Irrigation_Type': 1,
            'Fertilizer_Used': 200.0,
            'Pesticide_Used': 10.0
        }
    ])
    
    # Ensure columns are in the correct order
    sample_data = sample_data[feature_columns]
    
    print("✓ Sample data created")
    print(f"\nSample Input Features:")
    print(sample_data.T)
    
    return sample_data


def make_prediction(model, scaler, data):
    """Make prediction using the model"""
    print("\n" + "="*60)
    print("Making Prediction")
    print("="*60)
    
    # Scale the data
    data_scaled = scaler.transform(data)
    
    # Make prediction
    prediction = model.predict(data_scaled)[0]
    
    print(f"\n🌾 Predicted Crop Yield: {prediction:.2f} tons per hectare")
    print("="*60)
    
    return prediction


def load_and_display_metrics():
    """Load and display model performance metrics"""
    print("\n" + "="*60)
    print("Model Performance Metrics")
    print("="*60)
    
    import json
    
    with open('Reports/model_metrics.json', 'r') as f:
        metrics = json.load(f)
    
    for model_name, model_metrics in metrics.items():
        print(f"\n{model_name.upper()}:")
        print(f"  RMSE: {model_metrics['RMSE']:.4f}")
        print(f"  MAE: {model_metrics['MAE']:.4f}")
        print(f"  R² Score: {model_metrics['R2_Score']:.4f}")
    
    print("="*60)


def demonstrate_batch_predictions(model, scaler):
    """Demonstrate batch predictions"""
    print("\n" + "="*60)
    print("Batch Prediction Demo")
    print("="*60)
    
    # Load sample test data
    X_test = pd.read_csv('Data/Test/X_test.csv').head(5)
    y_test = pd.read_csv('Data/Test/y_test.csv').head(5)
    
    # Make predictions
    predictions = model.predict(X_test)
    
    # Create comparison DataFrame
    comparison = pd.DataFrame({
        'Actual': y_test.values.ravel(),
        'Predicted': predictions,
        'Error': y_test.values.ravel() - predictions
    })
    
    print("\nBatch Predictions (First 5 samples):")
    print(comparison.to_string())
    print("\n" + "="*60)


def main():
    """Main demo function"""
    print("\n" + "="*60)
    print("🌾 CROP YIELD PREDICTION - MODEL DEMO 🌾")
    print("="*60)
    
    try:
        # Load model and scaler
        model, scaler = load_model_and_scaler()
        
        # Display model metrics
        load_and_display_metrics()
        
        # Create sample data
        sample_data = create_sample_data()
        
        # Make single prediction
        prediction = make_prediction(model, scaler, sample_data)
        
        # Demonstrate batch predictions
        demonstrate_batch_predictions(model, scaler)
        
        print("\n✓ Demo completed successfully!")
        print("\nNext steps:")
        print("1. Modify the sample data in create_sample_data()")
        print("2. Run the demo again to see different predictions")
        print("3. Integrate the model into your application")
        print("4. Deploy the model using Flask/FastAPI")
        
    except FileNotFoundError as e:
        print(f"\n✗ Error: {e}")
        print("\nPlease run the pipeline first:")
        print("  python main.py")
    
    except Exception as e:
        print(f"\n✗ Unexpected error: {e}")


if __name__ == "__main__":
    main()
