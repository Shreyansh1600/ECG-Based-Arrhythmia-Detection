from flask import Flask, render_template, request, jsonify
import pandas as pd
import numpy as np
from ecg_model import ECGHealthPredictor
import os

app = Flask(__name__)

# Initialize the ECG predictor
predictor = ECGHealthPredictor()

# Load or train model on startup
model_path = os.path.join(os.path.dirname(__file__), 'ecg_model.pkl')
if os.path.exists(model_path):
    print("Loading existing model...")
    if not predictor.load_model():
        print("Failed to load model, training new one...")
        predictor.train_model('processed_ecg_data.csv')
else:
    print("Training new model...")
    predictor.train_model('processed_ecg_data.csv')

@app.route('/')
def index():
    """Main page with ECG prediction form"""
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    """API endpoint for ECG health prediction"""
    try:
        # Get form data
        features = {
            'mean': float(request.form.get('mean', 0)),
            'std': float(request.form.get('std', 0.1)),
            'var': float(request.form.get('var', 0.01)),
            'min': float(request.form.get('min', -0.15)),
            'max': float(request.form.get('max', 0.5)),
            'range': float(request.form.get('range', 0.65)),
            'skewness': float(request.form.get('skewness', 2.8)),
            'kurtosis': float(request.form.get('kurtosis', 10.5)),
            'dominant_freq': float(request.form.get('dominant_freq', 2.0)),
            'spectral_centroid': float(request.form.get('spectral_centroid', 4.4)),
            'heart_rate': float(request.form.get('heart_rate', 70)),
            'hrv': float(request.form.get('hrv', 0))
        }
        
        # Make prediction
        result = predictor.predict_health(features)
        
        return jsonify({
            'success': True,
            'prediction': result['health_status'],
            'confidence': f"{result['confidence']:.2%}",
            'probabilities': {
                'healthy': f"{result['probabilities']['healthy']:.2%}",
                'abnormal': f"{result['probabilities']['abnormal']:.2%}"
            }
        })
        
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        })

@app.route('/sample_data')
def sample_data():
    """Get sample ECG data for testing"""
    try:
        data = pd.read_csv('processed_ecg_data.csv')
        # Get a random sample
        sample = data.sample(n=1).iloc[0]
        
        # Convert to dict and remove label/patient_id
        sample_dict = sample.to_dict()
        sample_dict.pop('label', None)
        sample_dict.pop('patient_id', None)
        
        return jsonify({
            'success': True,
            'data': sample_dict
        })
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        })

@app.route('/stats')
def stats():
    """Show dataset statistics"""
    try:
        data = pd.read_csv('processed_ecg_data.csv')
        stats = {
            'total_samples': len(data),
            'healthy_samples': int(data[data['label'] == 0].shape[0]),
            'abnormal_samples': int(data[data['label'] == 1].shape[0]),
            'features': list(data.columns[:-2])  # Exclude label and patient_id
        }
        return render_template('stats.html', stats=stats)
    except Exception as e:
        return f"Error loading stats: {e}"

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
