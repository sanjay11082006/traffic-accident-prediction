import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import joblib

# 1. Load final dataset
df = pd.read_csv("final_accident_dataset.csv")
print("Dataset Loaded Successfully")
print(df.head())

# 2. Split features and target
X = df.drop('HighAccidentState', axis=1)
y = df['HighAccidentState']

# 3. Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 4. Choose model (Random Forest)
model = RandomForestClassifier(n_estimators=100, random_state=42)

model.fit(X_train, y_train)

# 5. Make predictions
y_pred = model.predict(X_test)

# 6. Evaluate the model
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

print("\nAccuracy:", accuracy_score(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# 7. Save the trained model for frontend
import joblib
joblib.dump(model, "traffic_accident_model.pkl")

print("\nModel training complete! Saved as traffic_accident_model.pkl")
