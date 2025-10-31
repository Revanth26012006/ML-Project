# preprocessing/preprocess_academic.py
import pandas as pd
import os

def preprocess_academic(input_path="datasets/Students_Performance_data_set.xlsx",
                        output_path="datasets/processed/academic_cleaned.csv"):
    """
    Cleans and encodes academic dataset:
    - Handles both .csv and .xlsx
    - Drops irrelevant columns
    - Encodes categorical attributes
    """
    # Load
    if input_path.endswith(".xlsx"):
        df = pd.read_excel(input_path)
    else:
        df = pd.read_csv(input_path)

    print("Original columns:", df.columns.tolist())

    # Drop irrelevant columns if exist
    drop_cols = ["StudentID", "Name", "Address", "Email", "Timestamp"]
    df = df.drop([c for c in drop_cols if c in df.columns], axis=1, errors='ignore')

    # Fill missing numeric values
    df = df.fillna(df.median(numeric_only=True))

    # Encode categorical features
    df = pd.get_dummies(df, drop_first=True)

    # Normalize numeric features
    numeric_cols = df.select_dtypes(include=['int64', 'float64']).columns
    df[numeric_cols] = (df[numeric_cols] - df[numeric_cols].mean()) / df[numeric_cols].std()

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"✅ Processed academic data saved to {output_path}")
    return df

if __name__ == "__main__":
    preprocess_academic()
