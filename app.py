from flask import Flask, render_template, request, jsonify
import joblib
import pandas as pd
import numpy as np
import os

app = Flask(__name__)

# Load model and encoders
try:
    model = joblib.load('models/flight_delay_model.pkl')
    feature_cols = joblib.load('models/feature_cols.pkl')
    label_encoders = joblib.load('models/label_encoders.pkl')
    metrics = joblib.load('models/model_metrics.pkl')
    print("✓ Model loaded successfully!")
    print(f"✓ Features: {feature_cols}")
except Exception as e:
    print(f"❌ Error loading model: {e}")
    model = None
    feature_cols = []
    label_encoders = {}
    metrics = {}

@app.route('/')
def index():
    return render_template('index.html', metrics=metrics)

@app.route('/predict', methods=['POST'])
def predict():
    try:
        if model is None:
            return jsonify({'error': 'Model not loaded. Please train the model first by running: python model.py'}), 400
        
        # Get form data
        data = request.form.to_dict()
        print(f"Received data: {data}")
        
        # Create input dictionary matching feature columns
        input_data = {}
        
        # Map form fields to actual feature column names
        field_mapping = {
            'airline': ['Operating_Airline', 'IATA_Code_Operating_Airline'],
            'origin': ['Origin'],
            'destination': ['Dest'],
            'distance': ['Distance'],
            'month': ['Month'],
            'day_of_month': ['DayofMonth'],
            'day_of_week': ['DayOfWeek'],
            'hour': ['hour']
        }
        
        # Fill input data based on available features
        for form_field, possible_cols in field_mapping.items():
            for col in possible_cols:
                if col in feature_cols and form_field in data:
                    input_data[col] = data[form_field]
                    break
        
        print(f"Mapped input data: {input_data}")
        
        # Create dataframe
        df = pd.DataFrame([input_data])
        
        # Ensure all feature columns are present
        for col in feature_cols:
            if col not in df.columns:
                df[col] = 0  # Default value
        
        # Encode categorical variables
        for col in label_encoders:
            if col in df.columns:
                le = label_encoders[col]
                try:
                    # Convert to string and encode
                    value = str(df[col].iloc[0]).upper()
                    df[col] = le.transform([value])[0]
                except (ValueError, KeyError):
                    # If unknown category, use the most frequent one (index 0)
                    print(f"Warning: Unknown value for {col}, using default")
                    df[col] = 0
        
       
        numeric_cols = [col for col in feature_cols if col not in label_encoders]
        for col in numeric_cols:
            df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0)
        
        
        df = df[feature_cols]
        
        print(f"Final input shape: {df.shape}")
        print(f"Final input data:\n{df}")
        
       
        prediction = model.predict(df)[0]
        probability = model.predict_proba(df)[0]
        
        result = {
            'prediction': 'Delayed' if prediction == 1 else 'On Time',
            'probability': float(probability[1]),
            'confidence': float(max(probability))
        }
        
        print(f"Prediction result: {result}")
        return jsonify(result)
    
    except Exception as e:
        print(f"Error during prediction: {str(e)}")
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)}), 400

@app.route('/metrics')
def get_metrics():
    return jsonify(metrics)

@app.route('/health')
def health():
    return jsonify({
        'status': 'ok',
        'model_loaded': model is not None,
        'features': feature_cols
    })

if __name__ == '__main__':
    print("\n" + "="*60)
    print("FLIGHT DELAY PREDICTOR - STARTING SERVER")
    print("="*60)
    if model is None:
        print("⚠ WARNING: Model not loaded!")
        print("Please run: python model.py")
    else:
        print(f"✓ Model ready with {len(feature_cols)} features")
    print("✓ Server starting on http://127.0.0.1:5000")
    print("="*60 + "\n")
    app.run(debug=True, port=5000)