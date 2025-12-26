from flask import Flask, render_template, request, jsonify
import joblib
import pandas as pd
import numpy as np
import os
import json

app = Flask(__name__)

# Load models and metadata
models = {
    'linear_regression': joblib.load('lr_model.pkl'),
    'random_forest': joblib.load('rf_model.pkl')
}
encoders = joblib.load('encoders.pkl')
feature_names = joblib.load('feature_names.pkl')

# Load metrics
if os.path.exists('model_metrics.json'):
    with open('model_metrics.json', 'r') as f:
        metrics = json.load(f)
else:
    # Fallback if file doesn't exist
    metrics = {
        'linear_regression': {'r2': 0.3328, 'mae': 3.4075, 'rmse': 4.1844},
        'random_forest': {'r2': 0.9977, 'mae': 0.1924, 'rmse': 0.2468}
    }

@app.route('/')
def index():
    dropdowns = {
        'crops': encoders['CROP TYPE'].classes_.tolist(),
        'soils': encoders['SOIL TYPE'].classes_.tolist(),
        'regions': encoders['REGION'].classes_.tolist(),
        'weathers': encoders['WEATHER CONDITION'].classes_.tolist(),
        'temps': ['10-20', '20-30', '30-40', '40-50']
    }
    
    model_info = {
        'linear_regression': {
            'name': 'Linear Regression', 
            'r2': f"{metrics['linear_regression']['r2']:.4f}",
            'mae': f"{metrics['linear_regression']['mae']:.4f}",
            'rmse': f"{metrics['linear_regression']['rmse']:.4f}"
        },
        'random_forest': {
            'name': 'Random Forest', 
            'r2': f"{metrics['random_forest']['r2']:.4f}",
            'mae': f"{metrics['random_forest']['mae']:.4f}",
            'rmse': f"{metrics['random_forest']['rmse']:.4f}"
        }
    }
    return render_template('index.html', model_info=model_info, **dropdowns)

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.json
        model_type = data.get('model_type', 'random_forest')
        
        if model_type not in models:
            return jsonify({'success': False, 'error': 'Invalid model type'})
            
        model = models[model_type]
        
        # Prepare input for model
        input_data = {}
        
        # Encode categorical inputs
        for col in ['CROP TYPE', 'SOIL TYPE', 'REGION', 'WEATHER CONDITION']:
            val = data.get(col)
            input_data[col] = encoders[col].transform([val])[0]
            
        # Handle temperature
        temp_range = data.get('TEMPERATURE')
        low, high = map(int, temp_range.split('-'))
        input_data['TEMPERATURE'] = (low + high) / 2
        
        # Convert to DataFrame with correct feature order
        df_input = pd.DataFrame([input_data])[feature_names]
        
        # Predict
        prediction = model.predict(df_input)[0]
        
        return jsonify({
            'success': True,
            'prediction': f"{prediction:.2f}",
            'unit': 'mm/day',
            'model_used': model_type.replace('_', ' ').title()
        })
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        })

if __name__ == '__main__':
    app.run(debug=True, port=5001)
