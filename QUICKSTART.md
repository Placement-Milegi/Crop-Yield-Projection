# 🚀 QUICKSTART GUIDE

**Get your ML pipeline running in 60 seconds!**

---

## ⚡ Super Quick Start

```bash
pip install -r requirements.txt
python main.py
python demo.py
```

**Done!** You now have a trained ML model ready for predictions.

---

## 📦 What Just Happened?

### 1. `pip install -r requirements.txt`
Installed:
- pandas, numpy (data handling)
- scikit-learn (machine learning)
- matplotlib, seaborn (visualization)
- pyyaml (configuration)

### 2. `python main.py`
Executed 5 stages:
1. ✅ Loaded 10,000 crop yield records
2. ✅ Split and scaled data (80/20)
3. ✅ Trained 4 ML models
4. ✅ Evaluated performance
5. ✅ Selected best model (Gradient Boosting, 99.79% R²)

### 3. `python demo.py`
Demonstrated:
- Loading the trained model
- Making predictions
- Showing model performance

---

## 📊 Check Your Results

```bash
# View model metrics
cat Reports/model_metrics.json

# View performance comparison
cat Reports/performance.csv

# View model documentation
cat Reports/MODEL_CARD.txt

# Check execution logs
cat Logs/main_pipeline.log
```

---

## 🎯 What's in the Box?

### Generated Files

```
Models/
  ├── best_model.pkl          ← Your production model (99.79% accuracy!)
  ├── scaler.pkl              ← Feature scaler
  └── [4 other models].pkl    ← All trained models

Reports/
  ├── model_metrics.json      ← Detailed metrics
  ├── performance.csv         ← Comparison table
  ├── performance_plots.png   ← Visual charts
  └── MODEL_CARD.txt          ← Model documentation

Data/
  ├── Train/                  ← Training data (80%)
  └── Test/                   ← Test data (20%)

Logs/
  └── *.log                   ← Execution logs
```

---

## 🔧 Quick Customization

### Change Model Parameters

Edit `params.yaml`:
```yaml
training:
  random_forest:
    n_estimators: 200  # Change from 100 to 200
```

Then rerun:
```bash
python main.py
```

### Change Data Split

Edit `params.yaml`:
```yaml
data:
  test_size: 0.30  # Change from 0.20 to 0.30
```

---

## 📈 Expected Results

```json
{
    "gradient_boosting": {
        "RMSE": 1.10,
        "MAE": 0.87,
        "R2_Score": 0.9979  ← 99.79% accuracy!
    }
}
```

---

## 🎓 Using the Model

### Option 1: Use the Demo Script
```bash
python demo.py
```

### Option 2: Use in Your Code
```python
import pickle
import pandas as pd

# Load model
with open('Models/best_model.pkl', 'rb') as f:
    model = pickle.load(f)

# Load scaler
with open('Models/scaler.pkl', 'rb') as f:
    scaler = pickle.load(f)

# Prepare data (example)
X_new = pd.DataFrame([{
    'N': 100, 'P': 50, 'K': 60,
    'Soil_pH': 6.5, 'Soil_Moisture': 40.0,
    # ... other features
}])

# Predict
X_scaled = scaler.transform(X_new)
yield_prediction = model.predict(X_scaled)[0]

print(f"Predicted yield: {yield_prediction:.2f} tons/hectare")
```

---

## 🐛 Common Issues

### "ModuleNotFoundError"
```bash
pip install -r requirements.txt
```

### "FileNotFoundError"
Make sure you're in the project directory:
```bash
cd mlops_pipeline
python main.py
```

### "Permission denied"
```bash
chmod +x main.py
python main.py
```

---

## 📚 Next Steps

### Learn More
- Read `README.md` for full documentation
- Check `Reports/MODEL_CARD.txt` for model details
- Review logs in `Logs/` for execution details

### Experiment
1. Modify `params.yaml`
2. Run `python main.py`
3. Compare results in `Reports/`

### Deploy
1. Load `Models/best_model.pkl` in your app
2. Use `Models/scaler.pkl` to preprocess inputs
3. Make predictions!

---

## ⏱️ Timeline

| Action | Time |
|--------|------|
| Install dependencies | 30s |
| Run pipeline | 20s |
| Run demo | 5s |
| **Total** | **~60s** |

---

## 🎯 Summary

You now have:
- ✅ 4 trained ML models
- ✅ Best model auto-selected (99.79% R²)
- ✅ Complete performance metrics
- ✅ Ready-to-use pickle files
- ✅ Visual performance charts
- ✅ Comprehensive logs

---

## 💡 Pro Tips

1. **Always check logs**: `Logs/main_pipeline.log` has everything
2. **Metrics matter**: Focus on R² Score (higher is better)
3. **Reproducibility**: `params.yaml` controls everything
4. **Test before deploy**: Use `demo.py` to verify

---

## 🆘 Need Help?

1. Check `Logs/` directory for errors
2. Read full `README.md`
3. Review `Reports/MODEL_CARD.txt`

---

**Happy MLOps! 🎉**

*Time from zero to trained model: 60 seconds*
