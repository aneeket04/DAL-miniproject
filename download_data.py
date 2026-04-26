"""
Download script for the Kaggle Superstore Sales dataset.
Run once to pull the CSV locally.

Requires:
  - opendatasets (pip install opendatasets)
  - Your Kaggle API credentials (kaggle.json) in ~/.kaggle/
"""
import opendatasets as od
import pandas as pd
import os

URL = "https://www.kaggle.com/datasets/vivek468/superstore-dataset-final"

if not os.path.exists("superstore-dataset-final"):
    print("Downloading dataset from Kaggle...")
    od.download(URL)
else:
    print("Dataset already exists. Skipping download.")

# The file name in this dataset is 'Sample - Superstore.csv'
src = "superstore-dataset-final/Sample - Superstore.csv"
df = pd.read_csv(src, encoding='latin-1')
print(f"\nShape: {df.shape}")
print(f"Date range: {df['Order Date'].min()} to {df['Order Date'].max()}")
print(f"Categories: {df['Category'].unique().tolist()}")
print(f"Sub-Categories: {df['Sub-Category'].nunique()}")

# Save clean copy for easier access
df.to_csv("superstore.csv", index=False, encoding='latin-1')
print("\nSaved as superstore.csv for notebook/dashboard use.")
