import os
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report
from sklearn.model_selection import GridSearchCV

def evaluate_model(y_test, y_pred, model_name):
    print(f"--- Evaluation for {model_name} ---")
    print(classification_report(y_test, y_pred))
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    
    cm = confusion_matrix(y_test, y_pred)
    print(f"Confusion Matrix:\n{cm}\n")
    return {'Accuracy': acc, 'Precision': prec, 'Recall': rec, 'F1': f1}

def train_models(data_dir, model_dir, output_dir):
    print("Starting Model Training Pipeline...")
    
    X_train = pd.read_csv(os.path.join(data_dir, 'X_train_fe.csv'))
    X_test = pd.read_csv(os.path.join(data_dir, 'X_test_fe.csv'))
    y_train = pd.read_csv(os.path.join(data_dir, 'y_train.csv')).values.ravel()
    y_test = pd.read_csv(os.path.join(data_dir, 'y_test.csv')).values.ravel()
    
    os.makedirs(model_dir, exist_ok=True)
    os.makedirs(output_dir, exist_ok=True)
    
    results = {}
    
    # 1. Logistic Regression (Baseline)
    print("Training Logistic Regression...")
    lr_model = LogisticRegression(max_iter=1000, random_state=42)
    lr_model.fit(X_train, y_train)
    y_pred_lr = lr_model.predict(X_test)
    results['Logistic Regression'] = evaluate_model(y_test, y_pred_lr, "Logistic Regression")
    
    # 2. Random Forest
    print("Training Random Forest...")
    rf_model = RandomForestClassifier(random_state=42)
    rf_model.fit(X_train, y_train)
    y_pred_rf = rf_model.predict(X_test)
    results['Random Forest'] = evaluate_model(y_test, y_pred_rf, "Random Forest")
    
    # 3. XGBoost
    print("Training XGBoost...")
    xgb_model = XGBClassifier(random_state=42, use_label_encoder=False, eval_metric='logloss')
    xgb_model.fit(X_train, y_train)
    y_pred_xgb = xgb_model.predict(X_test)
    results['XGBoost'] = evaluate_model(y_test, y_pred_xgb, "XGBoost")
    
    # Compare
    results_df = pd.DataFrame(results).T
    print("\n--- Model Comparison ---")
    print(results_df)
    
    # Tuning Random Forest (Simple Grid Search)
    print("\n--- Tuning Random Forest ---")
    param_grid = {
        'n_estimators': [100, 200],
        'max_depth': [10, 20, None],
        'min_samples_split': [2, 5]
    }
    grid_search = GridSearchCV(estimator=RandomForestClassifier(random_state=42), param_grid=param_grid, cv=3, scoring='f1', n_jobs=-1)
    grid_search.fit(X_train, y_train)
    
    best_rf = grid_search.best_estimator_
    print(f"Best RF Params: {grid_search.best_params_}")
    y_pred_best_rf = best_rf.predict(X_test)
    results['Tuned Random Forest'] = evaluate_model(y_test, y_pred_best_rf, "Tuned Random Forest")
    
    # Select best model based on F1 Score (churn prediction usually prioritizes recall/F1 over accuracy)
    final_results_df = pd.DataFrame(results).T
    best_model_name = final_results_df['F1'].idxmax()
    print(f"\nBest Model selected: {best_model_name}")
    
    if best_model_name == 'Logistic Regression':
        best_model = lr_model
    elif best_model_name == 'Random Forest':
        best_model = rf_model
    elif best_model_name == 'XGBoost':
        best_model = xgb_model
    else:
        best_model = best_rf
        
    # Export best model
    model_path = os.path.join(model_dir, 'best_model.pkl')
    joblib.dump(best_model, model_path)
    print(f"Best model exported to {model_path}")
    
    # Save feature columns to ensure app uses exact order
    joblib.dump(list(X_train.columns), os.path.join(model_dir, 'features.pkl'))
    print("Feature columns saved.")
    
    # Feature Importance Plot
    if hasattr(best_model, 'feature_importances_'):
        importances = best_model.feature_importances_
        features = X_train.columns
        feat_df = pd.DataFrame({'Feature': features, 'Importance': importances}).sort_values(by='Importance', ascending=False)
        
        plt.figure(figsize=(10,6))
        sns.barplot(data=feat_df.head(10), x='Importance', y='Feature')
        plt.title(f'Top 10 Feature Importances ({best_model_name})')
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'feature_importance.png'))
        plt.close()
        print("Feature importance plot saved.")
    elif hasattr(best_model, 'coef_'):
        # For Logistic Regression
        importances = best_model.coef_[0]
        features = X_train.columns
        feat_df = pd.DataFrame({'Feature': features, 'Importance': np.abs(importances)}).sort_values(by='Importance', ascending=False)
        
        plt.figure(figsize=(10,6))
        sns.barplot(data=feat_df.head(10), x='Importance', y='Feature')
        plt.title(f'Top 10 Feature Importances (Absolute Coef) ({best_model_name})')
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'feature_importance.png'))
        plt.close()
        print("Feature importance plot saved.")

if __name__ == "__main__":
    data_dir = os.path.join(os.path.dirname(__file__), '..', 'data')
    model_dir = os.path.join(os.path.dirname(__file__), '..', 'model')
    output_dir = os.path.join(os.path.dirname(__file__), '..', 'images')
    train_models(data_dir, model_dir, output_dir)
