import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib
import os

class ECGHealthPredictor:
    def __init__(self):
        self.model = RandomForestClassifier(n_estimators=100, random_state=42)
        self.scaler = StandardScaler()
        self.feature_columns = None
        
    def load_data(self, csv_path):
        """Load ECG data from CSV file"""
        try:
            data = pd.read_csv(csv_path)
            return data
        except Exception as e:
            print(f"Error loading data: {e}")
            return None
    
    def prepare_features(self, data):
        """Prepare features for training/prediction"""
        # Remove non-feature columns
        feature_cols = [col for col in data.columns if col not in ['label', 'patient_id']]
        X = data[feature_cols]
        y = data['label'] if 'label' in data.columns else None
        
        self.feature_columns = feature_cols
        return X, y
    
    def train_model(self, csv_path):
        """Train the ECG health prediction model"""
        # Load data
        data = self.load_data(csv_path)
        if data is None:
            return False
        
        # Prepare features
        X, y = self.prepare_features(data)
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Train model
        self.model.fit(X_train_scaled, y_train)
        
        # Evaluate model
        y_pred = self.model.predict(X_test_scaled)
        accuracy = accuracy_score(y_test, y_pred)
        
        print(f"Model trained successfully!")
        print(f"Accuracy: {accuracy:.4f}")
        print("\nClassification Report:")
        print(classification_report(y_test, y_pred))
        
        # Save model and scaler
        self.save_model()
        
        return True
    
    def predict_health(self, features):
        """Predict health status from ECG features"""
        if isinstance(features, dict):
            # Convert dict to DataFrame with correct column order
            features_df = pd.DataFrame([features])[self.feature_columns]
        else:
            features_df = features
        
        # Scale features
        features_scaled = self.scaler.transform(features_df)
        
        # Make prediction
        prediction = self.model.predict(features_scaled)[0]
        probability = self.model.predict_proba(features_scaled)[0]
        
        return {
            'prediction': int(prediction),
            'health_status': 'Healthy' if prediction == 0 else 'Abnormal',
            'confidence': float(max(probability)),
            'probabilities': {
                'healthy': float(probability[0]),
                'abnormal': float(probability[1])
            }
        }
    
    def save_model(self):
        """Save trained model and scaler"""
        model_dir = os.path.dirname(os.path.abspath(__file__))
        joblib.dump(self.model, os.path.join(model_dir, 'ecg_model.pkl'))
        joblib.dump(self.scaler, os.path.join(model_dir, 'ecg_scaler.pkl'))
        
        # Save feature columns
        with open(os.path.join(model_dir, 'feature_columns.txt'), 'w') as f:
            f.write(','.join(self.feature_columns))
        
        print("Model saved successfully!")
    
    def load_model(self):
        """Load pre-trained model and scaler"""
        try:
            model_dir = os.path.dirname(os.path.abspath(__file__))
            self.model = joblib.load(os.path.join(model_dir, 'ecg_model.pkl'))
            self.scaler = joblib.load(os.path.join(model_dir, 'ecg_scaler.pkl'))
            
            # Load feature columns
            with open(os.path.join(model_dir, 'feature_columns.txt'), 'r') as f:
                self.feature_columns = f.read().strip().split(',')
            
            return True
        except Exception as e:
            print(f"Error loading model: {e}")
            return False

if __name__ == "__main__":
    # Train the model
    predictor = ECGHealthPredictor()
    csv_path = "processed_ecg_data.csv"
    
    if predictor.train_model(csv_path):
        print("\nTesting prediction with sample data...")
        
        # Test with sample features
        sample_features = {
            'mean': 0.001,
            'std': 0.102,
            'var': 0.010,
            'min': -0.167,
            'max': 0.539,
            'range': 0.707,
            'skewness': 2.787,
            'kurtosis': 10.598,
            'dominant_freq': 2.0,
            'spectral_centroid': 4.360,
            'heart_rate': 70,
            'hrv': 0
        }
        
        result = predictor.predict_health(sample_features)
        print(f"\nPrediction Result: {result}")
