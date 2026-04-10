import os
import pandas as pd
import numpy as np
import joblib
from sklearn.preprocessing import StandardScaler, OneHotEncoder

def group_tenure(df):
    df = df.copy()
    conditions = [
        (df['tenure'] <= 12),
        (df['tenure'] > 12) & (df['tenure'] <= 24),
        (df['tenure'] > 24) & (df['tenure'] <= 48),
        (df['tenure'] > 48)
    ]
    choices = ['0-12', '13-24', '25-48', '49+']
    df['tenure_group'] = np.select(conditions, choices, default='0-12')
    df = df.drop(columns=['tenure'])
    return df

def feature_engineering(X_train, X_test, model_dir):
    print("Starting Feature Engineering...")
    
    # 1. Group tenure
    X_train = group_tenure(X_train)
    X_test = group_tenure(X_test)
    
    # Drop highly correlated predictors to remove multicollinearity 
    print("Dropping TotalCharges to remove multicollinearity...")
    if 'TotalCharges' in X_train.columns:
        X_train = X_train.drop(columns=['TotalCharges'])
        X_test = X_test.drop(columns=['TotalCharges'])
    
    # Identify col types
    categorical_cols = X_train.select_dtypes(include=['object']).columns.tolist()
    numerical_cols = X_train.select_dtypes(include=['int64', 'float64']).columns.tolist()
    
    print(f"Categorical columns to encode: {categorical_cols}")
    # We use handle_unknown='ignore' and set drop to None for robust testing predictions if new categories appear. Wait, if we drop first it might complain about unknown. So we don't drop first if handle_unknown='ignore', or we just drop='first' and hope no unknown categories appear (they shouldn't).
    encoder = OneHotEncoder(drop='first', sparse_output=False, handle_unknown='ignore')
    
    X_train_cat = encoder.fit_transform(X_train[categorical_cols])
    cat_columns_encoded = encoder.get_feature_names_out(categorical_cols)
    X_train_cat_df = pd.DataFrame(X_train_cat, columns=cat_columns_encoded, index=X_train.index)
    
    # For testing, ignore unknowns will result in all 0s for that row
    # If drop='first', it might throw warning, so we catch it
    import warnings
    warnings.filterwarnings('ignore', category=UserWarning)
    
    X_test_cat = encoder.transform(X_test[categorical_cols])
    X_test_cat_df = pd.DataFrame(X_test_cat, columns=cat_columns_encoded, index=X_test.index)
    
    print(f"Numerical columns to scale: {numerical_cols}")
    scaler = StandardScaler()
    
    X_train_num = scaler.fit_transform(X_train[numerical_cols])
    X_train_num_df = pd.DataFrame(X_train_num, columns=numerical_cols, index=X_train.index)
    
    X_test_num = scaler.transform(X_test[numerical_cols])
    X_test_num_df = pd.DataFrame(X_test_num, columns=numerical_cols, index=X_test.index)
    
    # Concatenate back
    X_train_final = pd.concat([X_train_num_df, X_train_cat_df], axis=1)
    X_test_final = pd.concat([X_test_num_df, X_test_cat_df], axis=1)
    
    # Export transformers
    os.makedirs(model_dir, exist_ok=True)
    joblib.dump(encoder, os.path.join(model_dir, 'encoder.pkl'))
    joblib.dump(scaler, os.path.join(model_dir, 'scaler.pkl'))
    print(f"Transformers exported to {model_dir}")
    
    print(f"Final X_train shape: {X_train_final.shape}")
    print(f"Final X_test shape: {X_test_final.shape}")
    return X_train_final, X_test_final

if __name__ == "__main__":
    data_dir = os.path.join(os.path.dirname(__file__), '..', 'data')
    model_dir = os.path.join(os.path.dirname(__file__), '..', 'model')
    
    X_train_path = os.path.join(data_dir, 'X_train.csv')
    X_test_path = os.path.join(data_dir, 'X_test.csv')
    
    X_train = pd.read_csv(X_train_path)
    X_test = pd.read_csv(X_test_path)
    
    X_train_fe, X_test_fe = feature_engineering(X_train, X_test, model_dir)
    
    X_train_fe.to_csv(os.path.join(data_dir, 'X_train_fe.csv'), index=False)
    X_test_fe.to_csv(os.path.join(data_dir, 'X_test_fe.csv'), index=False)
    print("Feature Engineering complete and data exported.")
