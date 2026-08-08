"""
Downloads the IBM Telco Customer Churn dataset used by src/train.py.

The filename here MUST match the path read in src/train.py
(data/WA_Fn-UseC_-Telco-Customer-Churn.csv) or training will fail.
"""
import os
import urllib.request

URL = "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"
DEST = os.path.join("data", "WA_Fn-UseC_-Telco-Customer-Churn.csv")

os.makedirs("data", exist_ok=True)
urllib.request.urlretrieve(URL, DEST)
print(f"Downloaded successfully to {DEST}")