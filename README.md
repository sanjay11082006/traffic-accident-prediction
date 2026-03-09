# Traffic Road Accident Predictor (India) 🚗📊

This project is an end-to-end Machine Learning web application designed to predict whether a specific Indian State, Union Territory, or City is classified as a **High Risk State** for traffic accidents based on historical data.

The project features a full data pipeline including exploratory data analysis (EDA), feature engineering, model training, and a **Streamlit** interactive frontend.

---

## 🌟 Key Features

1. **High Risk Prediction**: Uses a trained **Random Forest Classifier** to predict if a region is likely to exceed the national average for accidents based on past patterns.
2. **Interactive Streamlit App**: A beautiful, user-friendly frontend allowing users to:
   - Pick sample rows directly from the dataset
   - Predict based on a selected State / UT / City
   - Upload custom CSVs for prediction
   - Manually input metrics like total deaths and injuries
3. **Robust Feature Engineering**: Replaces highly correlated leakage variables (like total accident counts) with smarter proportional ratios (e.g., `Injury_to_Cases_Ratio`, `Death_to_Cases_Ratio`, `Road_Railway_Ratio`) preventing model data leakage.
4. **Automated ML Pipeline**: Easily re-run scripts to clean data, build features, train the model, and evaluate performance.

---

## 📁 Project Structure

```text
Traffic-Road-Accident-Project/
├── app.py                         # Streamlit frontend application
├── data.csv                       # Raw traffic accident data
├── cleaned_accidents.csv          # Data after initial cleaning
├── final_accident_dataset.csv     # Features & target encoded for ML
├── eda.py                         # Exploratory Data Analysis script/visualizations
├── features.py                    # Feature engineering & data preparation script
├── model.py                       # ML model training and evaluation script
├── traffic_accident_model.pkl     # Saved Random Forest model
└── README.md                      # Project documentation
```

---

## 🛠️ Setup & Installation

### Prerequisites
Make sure you have **Python 3.8+** installed.

### 1. Clone the repository / Navigate to folder
```bash
cd "Traffic Road Accident Project"
```

### 2. Install Dependencies
You need `pandas`, `scikit-learn`, `matplotlib`, and `streamlit`. You can install them via pip:
```bash
pip install pandas scikit-learn matplotlib streamlit joblib
```

---

## 🚀 Usage Guide

### 1. Running the Data Pipeline (Optional)
If you update `data.csv` or want to retrain the model from scratch, run the scripts in order:

**Generate Features and Targets:**
```bash
python features.py
```
*This calculates the high-risk targets, drops leaky features, one-hot encodes categorical data, and outputs `final_accident_dataset.csv`.*

**Train the Machine Learning Model:**
```bash
python model.py
```
*This splits the dataset, trains the Random Forest classifier, prints an accuracy report, and saves it as `traffic_accident_model.pkl`.*

### 2. Launching the Web App
To start the interactive web UI:

```bash
python -m streamlit run app.py
```
or 
```bash
streamlit run app.py
```

The app will open automatically in your browser at `http://localhost:8501`.

---

## 📊 Data Insights & EDA
You can view various initial visualizations (Top 10 States, Road vs Railway distributions, Injury/Death correlation) by running the EDA script:
```bash
python eda.py
```

## 🧠 Model Details
- **Algorithm**: `RandomForestClassifier` (100 estimators)
- **Target Variable**: `HighAccidentState` (Binary: 1 if State total accidents > National Average, else 0)
- **Evaluation**: Reaches ~94% accuracy on the test set. Predicts based on geographic one-hot encoders and injury/death ratios rather than raw leak-prone counts.

---

*Built with ❤️ using Python, Scikit-Learn, and Streamlit.*
