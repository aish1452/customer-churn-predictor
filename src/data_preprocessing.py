import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

def load_data(filepath):
    print(f"Loading data from {filepath}...")
    return pd.read_csv(filepath)

def preprocess_data(df):
    print("Preprocessing data...")
    # Drop customerID as it is irrelevant for modeling
    if 'customerID' in df.columns:
        df = df.drop(columns=['customerID'])
    
    # TotalCharges is object, need to convert to numeric. Coerce errors to NaN.
    if 'TotalCharges' in df.columns:
        df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    
    # Handle missing values (e.g., those born from coercing TotalCharges)
    df = df.dropna()
    
    # Remove duplicates
    df = df.drop_duplicates()
    
    # Convert Churn to binary 1/0
    if 'Churn' in df.columns:
        df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})
        
    print(f"Shape after preprocessing: {df.shape}")
    return df

def perform_split(df):
    # Perform train-test split (80/20)
    X = df.drop(columns=['Churn'])
    y = df['Churn']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    return X_train, X_test, y_train, y_test

def main():
    data_dir = os.path.join(os.path.dirname(__file__), '..', 'data')
    os.makedirs(data_dir, exist_ok=True)
    filepath = os.path.abspath(os.path.join(data_dir, 'Telco-Customer-Churn.csv'))
    
    df = load_data(filepath)
    df_clean = preprocess_data(df)
    
    # Save the cleaned dataset for EDA
    processed_filepath = os.path.join(data_dir, 'Telco-Customer-Churn-Processed.csv')
    df_clean.to_csv(processed_filepath, index=False)
    print(f"Processed data saved to {processed_filepath}")
    
    # Optionally split and save
    X_train, X_test, y_train, y_test = perform_split(df_clean)
    X_train.to_csv(os.path.join(data_dir, 'X_train.csv'), index=False)
    X_test.to_csv(os.path.join(data_dir, 'X_test.csv'), index=False)
    y_train.to_csv(os.path.join(data_dir, 'y_train.csv'), index=False)
    y_test.to_csv(os.path.join(data_dir, 'y_test.csv'), index=False)
    print("Train/Test splits saved to data/")

if __name__ == "__main__":
    main()
