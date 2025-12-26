from flask import Flask, render_template, request, jsonify
import joblib
import pandas as pd
import numpy as np
import os

app = Flask(__name__)

# Load model and metadata
model = joblib.load('best_model.pkl')
encoders = joblib.load('encoders.pkl')
feature_names = joblib.load('feature_names.pkl')

@app.route('/')
def index():
    # Get unique values for dropdowns from original data if possible, or from encoders
    # Assuming the encoders have the classes
    dropdowns = {
        'crops': encoders['CROP TYPE'].classes_.tolist(),
        'soils': encoders['SOIL TYPE'].classes_.tolist(),
        'regions': encoders['REGION'].classes_.tolist(),
        'weathers': encoders['WEATHER CONDITION'].classes_.tolist(),
        'temps': ['10-20', '20-30', '30-40', '40-50']
    }
    return render_template('index.html', **dropdowns)

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.json
        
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
            'unit': 'mm/day'
        })
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        })

if __name__ == '__main__':
    app.run(debug=True, port=5001)
