# Retail Sales Analytics and Profit Forecasting
**Aditya Ravi | 16014223004 | DAL 2025-26**

## Overview
End-to-end data analytics project on US Superstore retail sales covering all 8 DAL experiments:
EDA, regression, sampling, clustering, probability distributions, statistical properties,
hypothesis testing, and time series forecasting.

Module 5: Business Analytics

## Dataset
Source: Kaggle - Sample Superstore Dataset (Vivek Chowdhary)
- 9,994 order records, 21 columns
- Date range: 2014-01-03 to 2017-12-30 (4 years)
- Categories: Furniture, Office Supplies, Technology
- 17 Sub-Categories, 4 Regions, 49 States
- Targets: Sales, Profit (continuous), is_profitable (binary)

## Files
- `superstore_mini_project.ipynb` - Jupyter notebook with all 8 experiments
- `dashboard.py` - Streamlit dashboard (dark purple + teal theme)
- `download_data.py` - downloads dataset from Kaggle
- `requirements.txt` - Python dependencies

## Setup
```bash
pip install -r requirements.txt
python download_data.py     # downloads dataset once
```

## Running the Dashboard
```bash
streamlit run dashboard.py
```
Opens at http://localhost:8501

## Running the Notebook
```bash
jupyter notebook superstore_mini_project.ipynb
```
Or open in Google Colab by uploading the `.ipynb` file.

## Notes
- If running on Python 3.13 and hitting `cgi` import errors, install `legacy-cgi`
  (already included in requirements.txt).
- Dashboard reads `superstore.csv` from the project folder. Make sure
  `download_data.py` has been run first.
