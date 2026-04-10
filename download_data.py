import os
import urllib.request

def download_dataset():
    url = "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"
    data_dir = "data"
    os.makedirs(data_dir, exist_ok=True)
    file_path = os.path.join(data_dir, "Telco-Customer-Churn.csv")
    
    print(f"Downloading dataset from {url}...")
    try:
        urllib.request.urlretrieve(url, file_path)
        print(f"Successfully downloaded to {file_path}")
    except Exception as e:
        print(f"Failed to download: {e}")

if __name__ == "__main__":
    download_dataset()
