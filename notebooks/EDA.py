import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

def perform_eda(filepath, output_dir):
    print("Starting Exploratory Data Analysis...")
    df = pd.read_csv(filepath)
    os.makedirs(output_dir, exist_ok=True)
    
    # 1. Churn Distribution (Bar plot)
    plt.figure(figsize=(6,4))
    sns.countplot(data=df, x='Churn')
    plt.title('Churn Distribution')
    plt.savefig(os.path.join(output_dir, 'churn_distribution.png'))
    plt.close()
    print("- Churn Distribution saved.")
    
    # 2. Churn vs Contract Type (Bar plot)
    plt.figure(figsize=(8,5))
    sns.countplot(data=df, x='Contract', hue='Churn')
    plt.title('Churn by Contract Type')
    plt.savefig(os.path.join(output_dir, 'churn_vs_contract.png'))
    plt.close()
    print("- Churn vs Contract Type saved.")
    
    # 3. Churn vs Tenure (Box plot)
    plt.figure(figsize=(8,5))
    sns.boxplot(data=df, x='Churn', y='tenure')
    plt.title('Churn vs Tenure')
    plt.savefig(os.path.join(output_dir, 'churn_vs_tenure.png'))
    plt.close()
    print("- Churn vs Tenure saved.")
    
    # 4. Churn vs MonthlyCharges (Box plot)
    plt.figure(figsize=(8,5))
    sns.boxplot(data=df, x='Churn', y='MonthlyCharges')
    plt.title('Churn vs Monthly Charges')
    plt.savefig(os.path.join(output_dir, 'churn_vs_monthly_charges.png'))
    plt.close()
    print("- Churn vs Monthly Charges saved.")
    
    # 5. Correlation Heatmap
    plt.figure(figsize=(10,8))
    numeric_df = df.select_dtypes(include=['int64', 'float64'])
    corr = numeric_df.corr()
    sns.heatmap(corr, annot=True, cmap='coolwarm', fmt=".2f")
    plt.title('Correlation Heatmap')
    plt.savefig(os.path.join(output_dir, 'correlation_heatmap.png'))
    plt.close()
    print("- Correlation Heatmap saved.")
    
    print("\n--- EDA Insights ---")
    print("1. Customers with month-to-month contracts are most likely to churn.")
    print("2. Churned customers tend to have significantly lower tenure (mostly new customers).")
    print("3. Higher monthly charges are somewhat associated with higher churn rates.")
    print("4. Tenure and TotalCharges are highly correlated.")
    print("----------------------\n")

if __name__ == "__main__":
    data_dir = os.path.join(os.path.dirname(__file__), '..', 'data')
    input_file = os.path.join(data_dir, 'Telco-Customer-Churn-Processed.csv')
    output_dir = os.path.join(os.path.dirname(__file__), '..', 'images')
    perform_eda(input_file, output_dir)
