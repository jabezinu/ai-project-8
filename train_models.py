import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import LabelEncoder
import joblib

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
lr_r2 = r2_score(y_test, lr_pred)

# Random Forest
rf_model = RandomForestRegressor(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)
rf_pred = rf_model.predict(X_test)
rf_r2 = r2_score(y_test, rf_pred)

print(f"Linear Regression R2 Score: {lr_r2:.4f}")
print(f"Random Forest R2 Score: {rf_r2:.4f}")

# Select and save best model
if rf_r2 > lr_r2:
    best_model = rf_model
    model_name = "Random Forest"
else:
    best_model = lr_model
    model_name = "Linear Regression"

print(f"Selected Model: {model_name}")

# Save model and encoders
joblib.dump(best_model, 'best_model.pkl')
joblib.dump(encoders, 'encoders.pkl')
joblib.dump(X.columns.tolist(), 'feature_names.pkl')

print("Model and metadata saved successfully.")
