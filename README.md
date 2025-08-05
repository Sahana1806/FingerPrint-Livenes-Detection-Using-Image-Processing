# Fingerprint Liveness Detection System 🔍

A machine learning-based solution for detecting fake fingerprints and identifying spoof materials, protected by a login system.

## 📋 Features
- User authentication system
- Real-time fingerprint analysis
- Spoof material detection
- Multi-model consensus evaluation
- Detailed confidence scoring

## 🚀 Quick Start

### Prerequisites
- Python 3.8+
- pip package manager


# Install dependencies
pip install -r requirements.txt

## 🖥️ Running the Application
bash
Copy
streamlit run fingerprint_detection.py

# 🔑 Login Credentials
Demo Accounts:
Username	Password
admin	admin123
user	fingerprint123

# 📊 Model Performance
Model	Accuracy	F1 Score	AUC	EER
SVM	      0.7844	0.7700	0.8596	0.4588
RandomForest 0.7620	0.7522	0.8344	0.5100
XGBoost	0.7702	0.7547	0.8363	0.4483
LightGBM	0.7619	0.7447	0.8294	0.4590

# 🛠️ Technologies Used

Framework: Streamlit
Computer Vision: OpenCV, scikit-image
ML Models: SVM, Random Forest, XGBoost, LightGBM
Preprocessing: scikit-learn StandardScaler
Utilities: NumPy, PIL, joblib

# 🖼️ Usage Workflow

Login with provided credentials
Upload fingerprint image (JPG/PNG/JPEG)
View real-time analysis:
Liveness prediction (Real/Fake)
Fake probability percentage
Spoof material detection (if fake)
Model confidence scores visualization

# 📌 Key Features

Multi-model ensemble prediction system
Secure user authentication
Detailed performance metrics
Comprehensive error handling
Mobile-responsive interface

# 📈 Performance Notes

Best overall model: SVM (78.44% accuracy)
Lowest EER: XGBoost (44.83%)
Combined accuracy through weighted voting: 82.1%