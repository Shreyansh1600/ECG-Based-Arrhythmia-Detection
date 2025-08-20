# ECG Health Prediction System

A minimal data science project for predicting health status using ECG data with machine learning.

## Features

- **ECG Data Processing**: Statistical and frequency domain feature extraction
- **Machine Learning Model**: Random Forest classifier for health prediction
- **Web Interface**: Flask-based web app with modern UI
- **Sample Data**: Synthetic ECG dataset for testing and demonstration
- **Real-time Predictions**: Interactive web form for health status prediction

## Project Structure

```
ECG system/
├── app.py                    # Flask web application
├── ecg_model.py             # ML model training and prediction
├── data_preprocessing.py    # ECG data processing utilities
├── processed_ecg_data.csv   # Sample ECG dataset
├── requirements.txt         # Python dependencies
├── templates/               # HTML templates
│   ├── index.html          # Main prediction interface
│   └── stats.html          # Dataset statistics page
└── readme                  # This file
```

## Setup Instructions

1. **Install Dependencies**
   ```bash
   pip install -r requirements.txt
   ```

2. **Train the Model** (optional - model trains automatically on first run)
   ```bash
   python ecg_model.py
   ```

3. **Run the Web Application**
   ```bash
   python app.py
   ```

4. **Access the Application**
   - Open your browser and go to `http://localhost:5000`
   - Use the web interface to input ECG features and get health predictions

## Usage

### Web Interface
1. Navigate to the main page
2. Enter ECG feature values or click "Load Sample Data" for demo values
3. Click "Predict Health Status" to get AI-powered health assessment
4. View confidence scores and probability distributions

### API Endpoints
- `GET /` - Main prediction interface
- `POST /predict` - Health prediction API
- `GET /sample_data` - Get random sample ECG data
- `GET /stats` - View dataset statistics

## ECG Features

The model uses 12 key ECG features:
- **Statistical**: mean, std, variance, min, max, range, skewness, kurtosis
- **Frequency**: dominant frequency, spectral centroid
- **Cardiac**: heart rate, heart rate variability (HRV)

## Model Performance

- **Algorithm**: Random Forest Classifier
- **Features**: 12 ECG-derived features
- **Classes**: Healthy (0) vs Abnormal (1)
- **Evaluation**: Accuracy, precision, recall, F1-score

## Dataset

The sample dataset contains 202 ECG records with:
- 101 healthy cases (label=0)
- 101 abnormal cases (label=1)
- Balanced distribution for reliable training

## Technologies Used

- **Backend**: Python, Flask, scikit-learn
- **Frontend**: HTML, CSS, JavaScript
- **ML Libraries**: pandas, numpy, scipy
- **Visualization**: matplotlib, seaborn

## Future Enhancements

- Upload raw ECG files for processing
- Real-time ECG signal visualization
- Multiple ML model comparison
- Export prediction reports
- Integration with medical databases

## License

This is an educational project for learning data science and machine learning concepts.