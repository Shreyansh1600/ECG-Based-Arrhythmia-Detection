import pandas as pd
import numpy as np
from scipy import signal
import matplotlib.pyplot as plt

class ECGDataProcessor:
    def __init__(self):
        self.sampling_rate = 360  # Common ECG sampling rate
        
    def load_raw_ecg(self, file_path):
        """Load raw ECG data from various formats"""
        try:
            if file_path.endswith('.csv'):
                data = pd.read_csv(file_path)
            else:
                # For other formats, assume single column of ECG values
                data = pd.read_csv(file_path, header=None, names=['ecg_signal'])
            return data
        except Exception as e:
            print(f"Error loading ECG data: {e}")
            return None
    
    def filter_ecg_signal(self, ecg_signal, lowcut=0.5, highcut=40):
        """Apply bandpass filter to ECG signal"""
        nyquist = 0.5 * self.sampling_rate
        low = lowcut / nyquist
        high = highcut / nyquist
        
        # Design Butterworth filter
        b, a = signal.butter(4, [low, high], btype='band')
        filtered_signal = signal.filtfilt(b, a, ecg_signal)
        
        return filtered_signal
    
    def detect_r_peaks(self, ecg_signal, height_threshold=0.3):
        """Detect R-peaks in ECG signal"""
        # Find peaks with minimum distance and height
        peaks, _ = signal.find_peaks(
            ecg_signal, 
            height=height_threshold * np.max(ecg_signal),
            distance=int(0.6 * self.sampling_rate)  # Minimum 600ms between peaks
        )
        return peaks
    
    def calculate_heart_rate(self, r_peaks):
        """Calculate heart rate from R-peaks"""
        if len(r_peaks) < 2:
            return 0
        
        # Calculate RR intervals in seconds
        rr_intervals = np.diff(r_peaks) / self.sampling_rate
        
        # Heart rate in BPM
        heart_rate = 60 / np.mean(rr_intervals)
        return heart_rate
    
    def calculate_hrv(self, r_peaks):
        """Calculate Heart Rate Variability (HRV)"""
        if len(r_peaks) < 3:
            return 0
        
        # Calculate RR intervals in milliseconds
        rr_intervals = np.diff(r_peaks) / self.sampling_rate * 1000
        
        # RMSSD (Root Mean Square of Successive Differences)
        rmssd = np.sqrt(np.mean(np.diff(rr_intervals) ** 2))
        return rmssd
    
    def extract_statistical_features(self, ecg_signal):
        """Extract statistical features from ECG signal"""
        features = {
            'mean': np.mean(ecg_signal),
            'std': np.std(ecg_signal),
            'var': np.var(ecg_signal),
            'min': np.min(ecg_signal),
            'max': np.max(ecg_signal),
            'range': np.max(ecg_signal) - np.min(ecg_signal),
            'skewness': self._calculate_skewness(ecg_signal),
            'kurtosis': self._calculate_kurtosis(ecg_signal)
        }
        return features
    
    def extract_frequency_features(self, ecg_signal):
        """Extract frequency domain features"""
        # Compute FFT
        fft = np.fft.fft(ecg_signal)
        freqs = np.fft.fftfreq(len(ecg_signal), 1/self.sampling_rate)
        
        # Power spectral density
        psd = np.abs(fft) ** 2
        
        # Dominant frequency
        dominant_freq_idx = np.argmax(psd[:len(psd)//2])
        dominant_freq = abs(freqs[dominant_freq_idx])
        
        # Spectral centroid
        spectral_centroid = np.sum(freqs[:len(freqs)//2] * psd[:len(psd)//2]) / np.sum(psd[:len(psd)//2])
        
        return {
            'dominant_freq': dominant_freq,
            'spectral_centroid': abs(spectral_centroid)
        }
    
    def process_ecg_segment(self, ecg_signal, patient_id=0, label=None):
        """Process a single ECG segment and extract all features"""
        # Filter the signal
        filtered_signal = self.filter_ecg_signal(ecg_signal)
        
        # Detect R-peaks
        r_peaks = self.detect_r_peaks(filtered_signal)
        
        # Extract features
        statistical_features = self.extract_statistical_features(filtered_signal)
        frequency_features = self.extract_frequency_features(filtered_signal)
        
        # Calculate heart rate and HRV
        heart_rate = self.calculate_heart_rate(r_peaks)
        hrv = self.calculate_hrv(r_peaks)
        
        # Combine all features
        features = {
            **statistical_features,
            **frequency_features,
            'heart_rate': heart_rate,
            'hrv': hrv,
            'patient_id': patient_id
        }
        
        if label is not None:
            features['label'] = label
            
        return features
    
    def _calculate_skewness(self, data):
        """Calculate skewness"""
        mean = np.mean(data)
        std = np.std(data)
        return np.mean(((data - mean) / std) ** 3)
    
    def _calculate_kurtosis(self, data):
        """Calculate kurtosis"""
        mean = np.mean(data)
        std = np.std(data)
        return np.mean(((data - mean) / std) ** 4)
    
    def create_sample_data(self, num_samples=200):
        """Create sample ECG data for demonstration with realistic rounded values"""
        np.random.seed(42)
        features_list = []
        
        for i in range(num_samples):
            # Generate synthetic ECG-like features
            # Healthy samples (label=0) - first half
            if i < num_samples // 2:
                features = {
                    'mean': round(np.random.normal(0.001, 0.01), 4),
                    'std': round(np.random.normal(0.10, 0.01), 3),
                    'var': round(np.random.normal(0.010, 0.002), 4),
                    'min': round(np.random.normal(-0.15, 0.02), 3),
                    'max': round(np.random.normal(0.54, 0.05), 3),
                    'range': round(np.random.normal(0.70, 0.05), 3),
                    'skewness': round(np.random.normal(2.8, 0.3), 2),
                    'kurtosis': round(np.random.normal(10.5, 1.0), 2),
                    'dominant_freq': round(np.random.normal(2.0, 0.2), 1),
                    'spectral_centroid': round(np.random.normal(4.4, 0.3), 2),
                    'heart_rate': int(np.random.normal(70, 5)),
                    'hrv': round(np.random.normal(0, 5), 1),
                    'label': 0,
                    'patient_id': i
                }
            else:
                # Abnormal samples (label=1) - second half
                features = {
                    'mean': round(np.random.normal(0.005, 0.02), 4),
                    'std': round(np.random.normal(0.12, 0.02), 3),
                    'var': round(np.random.normal(0.015, 0.005), 4),
                    'min': round(np.random.normal(-0.20, 0.05), 3),
                    'max': round(np.random.normal(0.60, 0.08), 3),
                    'range': round(np.random.normal(0.80, 0.08), 3),
                    'skewness': round(np.random.normal(3.2, 0.5), 2),
                    'kurtosis': round(np.random.normal(12.0, 2.0), 2),
                    'dominant_freq': round(np.random.normal(2.5, 0.5), 1),
                    'spectral_centroid': round(np.random.normal(5.0, 0.5), 2),
                    'heart_rate': int(np.random.normal(85, 10)),
                    'hrv': round(np.random.normal(15, 8), 1),
                    'label': 1,
                    'patient_id': i
                }
            
            features_list.append(features)
        
        return pd.DataFrame(features_list)

if __name__ == "__main__":
    processor = ECGDataProcessor()
    
    # Create sample data if processed_ecg_data.csv doesn't exist or is small
    print("Creating enhanced sample ECG data...")
    sample_data = processor.create_sample_data(200)
    sample_data.to_csv('processed_ecg_data.csv', index=False)
    print(f"Created sample data with {len(sample_data)} records")
    print(f"Features: {list(sample_data.columns)}")
    print(f"Label distribution: {sample_data['label'].value_counts().to_dict()}")
