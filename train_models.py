import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.preprocessing import LabelEncoder
import joblib
import json

# Load data
df = pd.read_csv('crop_water_data.csv')

# Preprocessing
def preprocess_data(df):
    le_dict = {}
    categorical_cols = ['CROP TYPE', 'SOIL TYPE', 'REGION', 'WEATHER CONDITION']
    
    encoded_df = df.copy()
    for col in categorical_cols:
        le = LabelEncoder()
        encoded_df[col] = le.fit_transform(df[col])
        le_dict[col] = le
    
    # Handle TEMPERATURE (e.g., '10-20' -> 15)
    def handle_temp(temp_range):
        low, high = map(int, temp_range.split('-'))
        return (low + high) / 2
    
    encoded_df['TEMPERATURE'] = encoded_df['TEMPERATURE'].apply(handle_temp)
    
    return encoded_df, le_dict

encoded_df, encoders = preprocess_data(df)

# Split data
X = encoded_df.drop('WATER REQUIREMENT', axis=1)
y = encoded_df['WATER REQUIREMENT']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Linear Regression
lr_model = LinearRegression()
lr_model.fit(X_train, y_train)
lr_pred = lr_model.predict(X_test)
# Linear Regression Metrics
lr_r2 = r2_score(y_test, lr_pred)
lr_mse = mean_squared_error(y_test, lr_pred)
lr_mae = mean_absolute_error(y_test, lr_pred)
lr_rmse = np.sqrt(lr_mse)

# Random Forest
rf_model = RandomForestRegressor(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)
rf_pred = rf_model.predict(X_test)

# Random Forest Metrics
rf_r2 = r2_score(y_test, rf_pred)
rf_mse = mean_squared_error(y_test, rf_pred)
rf_mae = mean_absolute_error(y_test, rf_pred)
rf_rmse = np.sqrt(rf_mse)

print(f"Linear Regression - R2: {lr_r2:.4f}, MAE: {lr_mae:.4f}, RMSE: {lr_rmse:.4f}")
print(f"Random Forest - R2: {rf_r2:.4f}, MAE: {rf_mae:.4f}, RMSE: {rf_rmse:.4f}")

# Save metrics
metrics = {
    'linear_regression': {
        'r2': lr_r2,
        'mse': lr_mse,
        'mae': lr_mae,
        'rmse': lr_rmse
    },
    'random_forest': {
        'r2': rf_r2,
        'mse': rf_mse,
        'mae': rf_mae,
        'rmse': rf_rmse
    }
}

with open('model_metrics.json', 'w') as f:
    json.dump(metrics, f, indent=4)

# Save models and metadata
joblib.dump(lr_model, 'lr_model.pkl')
joblib.dump(rf_model, 'rf_model.pkl')
joblib.dump(encoders, 'encoders.pkl')
joblib.dump(X.columns.tolist(), 'feature_names.pkl')

print("Models and metadata saved successfully.")
