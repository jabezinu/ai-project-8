# 💧 HydroSmart: AI Plant Water Predictor

HydroSmart is a modern web application that uses Machine Learning to predict the daily water requirements (in mm/day) for various crops based on environmental factors. It helps farmers and gardeners optimize irrigation and conserve water.

## ✨ Key Features

- **AI-Powered Predictions**: Choose between different algorithms for precision or speed.
- **Support for Many Factors**: Accounts for Crop Type, Soil Type, Region, Temperature, and Weather.
- **Dual-Model Support**: Compare results from **Random Forest** (High Accuracy) and **Linear Regression** (Baseline).
- **Modern UI**: A clean, responsive, and easy-to-use interface with a premium feel.
- **Metric Insights**: View model performance metrics (R², MAE, RMSE) directly in the app.

## 🛠️ Tech Stack

- **Backend**: Python (Flask)
- **Machine Learning**: Scikit-learn (Random Forest, Linear Regression)
- **Frontend**: HTML5, Vanilla CSS (Modern UI), JavaScript
- **Data Handling**: Pandas, Joblib

## 🚀 Getting Started

### Prerequisites

- Python 3.8+
- Recommended: A virtual environment

### Installation

1. **Clone or Download** the project files.
2. **Install Dependencies**:
   ```bash
   pip install flask pandas scikit-learn joblib
   ```

### Training the Models

Before running the app, you need to train and save the AI models:
```bash
python train_models.py
```
This will generate the necessary `.pkl` files and `model_metrics.json`.

### Running the App

Start the Flask server:
```bash
python app.py
```
The app will be available at `http://127.0.0.1:5001`.

## 📖 How to Use

1. **Select an Algorithm**: Choose between Random Forest (more accurate) or Linear Regression.
2. **Fill in the Details**: Select your crop, soil type, region, temperature range, and current weather.
3. **Calculate**: Click "Calculate Water Needs".
4. **Get Results**: The app will display the estimated water requirement in **mm/day**.
   - *Tip*: 1 mm = 1 Liter per m². For smaller plants, you can convert this to milliliters (ml).

## 📊 Performance Comparison

Current models show the following accuracy on test data:

| Model | R² (Accuracy) | Mean Absolute Error (MAE) |
| :--- | :--- | :--- |
| **Random Forest** | ~0.99 | Low (Very Accurate) |
| **Linear Regression** | ~0.33 | Moderate (Simple Baseline) |

---
*Created with ❤️ for smarter agriculture.*
