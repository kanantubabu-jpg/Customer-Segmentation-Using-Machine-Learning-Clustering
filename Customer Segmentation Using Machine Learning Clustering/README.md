# Market & Customer Segmentation Analysis

This project demonstrates customer segmentation using the Mall Customers dataset with RFM analysis, PCA, and clustering.

## Project Overview

- `data/mall_customers.csv`: sample dataset with customer names and annual incomes in Indian Rupee format.
- `scripts/data_prep.py`: loads the dataset, converts `Annual Income` from INR string to numeric, and cleans the data.
- `scripts/rfm_clustering.py`: calculates RFM metrics, applies PCA, plots the elbow curve to choose cluster count, fits KMeans clusters, and plots segment profiles.
- `notebooks/market_customer_segmentation.ipynb`: interactive Jupyter notebook for step-by-step analysis.
- `requirements.txt`: Python dependencies.

## What You Learn

- RFM analysis: Recency, Frequency, Monetary scoring for customer segmentation.
- PCA: reducing dimensions to visualize cluster structure.
- Clustering: grouping customers by purchasing habits.
- Data cleanup: converting Indian currency strings to numeric values.

## Project Structure

```
2_task_summar_cluster_project/
├── data/
│   └── mall_customers.csv
├── notebooks/
│   └── market_customer_segmentation.ipynb
├── scripts/
│   ├── data_prep.py
│   └── rfm_clustering.py
├── requirements.txt
└── README.md
```

## Setup Steps

1. Create and activate a Python virtual environment.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

2. Install dependencies.

```powershell
pip install -r requirements.txt
```

3. Run the preprocessing script.

```powershell
python scripts\data_prep.py
```

4. Run the analysis and clustering script.

```powershell
python scripts\rfm_clustering.py
```

5. Open the notebook for an interactive analysis.

```powershell
jupyter notebook notebooks\market_customer_segmentation.ipynb
```

## Notes

- `Annual Income` in the dataset is stored in Indian currency format like `₹ 62,000`.
- The scripts convert that field to numeric INR values for analysis.
- Clusters are profiled using RFM metrics and plotted.
