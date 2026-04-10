# 📈 Customer Churn Prediction System

## 🌟 Overview
This project is an end-to-end Machine Learning pipeline designed to predict customer churn using the IBM Telco Customer Churn dataset. It features a complete ML workflow—from data preprocessing and feature engineering to model training and deployment via a premium, interactive Streamlit web application.

The goal is not only to predict *if* a customer will churn, but also to provide **actionable business insights** and strategic retention recommendations based on the customer's profile.

## 🛠️ Technology Stack
* **Language:** Python
* **Data Processing & ML:** Pandas, NumPy, Scikit-Learn, XGBoost
* **Visualization:** Matplotlib, Seaborn
* **Deployment & UI:** Streamlit (with custom CSS for modern aesthetics)

## 📁 Project Structure
* `data/`: Contains the raw and processed Telco Customer Churn CSV files, along with Train/Test splits.
* `notebooks/`: Includes Exploratory Data Analysis (EDA) scripts used to derive initial insights.
* `src/`: Core pipeline logic.
  * `data_preprocessing.py`: Handles missing values, type conversions, and data cleaning.
  * `feature_engineering.py`: Processes continuous variables via `StandardScaler` and categorical variables via `OneHotEncoder`.
  * `model_training.py`: Trains Logistic Regression, Random Forest, and XGBoost models. Uses Grid Search for hyperparameter tuning. Selects and exports the best model.
  * `business_insights.py`: Extracts diagnostic recommendations based on churn drivers.
* `images/`: Contains generated visual artifacts, such as feature importance plots.
* `model/`: Directory storing exported serialized models (`.pkl`) like the best predictor, scaler, and encoder.
* `app.py`: The main Streamlit web application showcasing predictions and strategic insights.

## 🚀 How to Run Locally

### 1. Install Dependencies
Make sure you have Python installed, then run:
```bash
pip install -r requirements.txt
```

### 2. Execute the ML Pipeline
To generate the necessary data splits, feature engineers, and train the model from scratch:
```bash
python src/data_preprocessing.py
python src/feature_engineering.py
python src/model_training.py
```
*(This will automatically populate the `data/` and `model/` folders.)*

### 3. Launch the Application
Start the Streamlit application to see the interactive predictor:
```bash
streamlit run app.py
```
The app will be available in your browser at `http://localhost:8501`.

## 📊 Business Value
This tool enables businesses to:
1. **Identify High-Risk Profiles:** Catch vulnerable demographics (e.g., Month-to-Month contracts, short tenure).
2. **Optimize Retention Spend:** Target specific factors like offering discounted One-Year contracts or tech support bundles rather than blanket discounts.
3. **Data-Driven Diagnostics:** Visualize feature importances driving customer behavior.
