# model/rf_academic_model.py
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
import joblib

def train_rf_academic():
    df = pd.read_csv("datasets/processed/academic_cleaned.csv")
    X = df.drop("RiskScore", axis=1, errors='ignore')  # optional target
    y = df.get("RiskScore", pd.Series([0]*len(X)))     # dummy if not present
    rf = RandomForestRegressor(n_estimators=200, random_state=42)
    rf.fit(X, y)
    joblib.dump(rf, "model/rf_academic_model.pkl")
    print("✅ Academic Random Forest model saved!")

if __name__ == "__main__":
    train_rf_academic()
