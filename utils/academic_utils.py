import pandas as pd
from sklearn.preprocessing import StandardScaler

def preprocess_academic_features(df):
    df = df.copy()
    df = df.select_dtypes(include=['number']).fillna(df.mean())
    scaler = StandardScaler()
    return scaler.fit_transform(df)
