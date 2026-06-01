import os
import matplotlib
if os.environ.get("HEADLESS") == "1":
    matplotlib.use("Agg")

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

SCRIPT_DIR = Path(__file__).resolve().parent
DATA_DIR = SCRIPT_DIR.parent / "data"
PLOTS_DIR = SCRIPT_DIR.parent / "plots"
INPUT_CSV = DATA_DIR / "mall_customers_clean.csv"
RFM_CSV = DATA_DIR / "mall_customers_rfm.csv"


def load_data() -> pd.DataFrame:
    return pd.read_csv(INPUT_CSV)


def compute_rfm(df: pd.DataFrame) -> pd.DataFrame:
    rfm = df.copy()
    rfm["Recency"] = rfm["LastPurchaseDays"]
    rfm["Frequency"] = rfm["NumPurchases"]
    rfm["Monetary"] = rfm["Annual Income INR"]
    rfm = rfm[["CustomerID", "CustomerName", "Gender", "Age", "Recency", "Frequency", "Monetary"]]
    return rfm


def scale_features(df: pd.DataFrame) -> np.ndarray:
    scaler = StandardScaler()
    return scaler.fit_transform(df[["Recency", "Frequency", "Monetary"]])


def reduce_dimensions(features: np.ndarray) -> np.ndarray:
    pca = PCA(n_components=2, random_state=42)
    return pca.fit_transform(features)


def plot_elbow(features: np.ndarray, max_k: int = 8) -> None:
    distortions = []
    ks = list(range(1, max_k + 1))
    for k in ks:
        model = KMeans(n_clusters=k, random_state=42, n_init=10)
        model.fit(features)
        distortions.append(model.inertia_)

    plt.figure(figsize=(8, 4))
    plt.plot(ks, distortions, marker='o')
    plt.xticks(ks)
    plt.xlabel('Number of clusters (k)')
    plt.ylabel('Within-cluster sum of squares (Inertia)')
    plt.title('Elbow Method for KMeans Clustering')
    plt.grid(True)
    plt.tight_layout()
    
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    plt.savefig(PLOTS_DIR / "elbow_method.png", dpi=150)
    print(f"Saved elbow plot to {PLOTS_DIR / 'elbow_method.png'}")
    plt.show()


def fit_kmeans(features: np.ndarray, k: int = 4) -> np.ndarray:
    model = KMeans(n_clusters=k, random_state=42, n_init=10)
    return model.fit_predict(features)


def plot_clusters(df: pd.DataFrame) -> None:
    sns.set(style="whitegrid")
    plt.figure(figsize=(10, 5))
    sns.scatterplot(
        data=df,
        x="PC1",
        y="PC2",
        hue="Cluster",
        palette="tab10",
        s=120,
        edgecolor="k",
    )
    plt.title("Customer Segments in PCA Space")
    plt.xlabel("Principal Component 1")
    plt.ylabel("Principal Component 2")
    plt.legend(title="Cluster")
    plt.tight_layout()
    
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    plt.savefig(PLOTS_DIR / "customer_segments.png", dpi=150)
    print(f"Saved cluster plot to {PLOTS_DIR / 'customer_segments.png'}")
    plt.show()


def profile_clusters(df: pd.DataFrame) -> pd.DataFrame:
    profile = df.groupby("Cluster")[['Recency', 'Frequency', 'Monetary']].mean().round(1)
    print("\nCluster profile summary:")
    print(profile)
    return profile


def main() -> None:
    df = load_data()
    rfm = compute_rfm(df)
    features = scale_features(rfm)
    plot_elbow(features, max_k=8)
    pca_data = reduce_dimensions(features)
    rfm["PC1"] = pca_data[:, 0]
    rfm["PC2"] = pca_data[:, 1]
    rfm["Cluster"] = fit_kmeans(features, k=4)
    rfm.to_csv(RFM_CSV, index=False)
    print(f"Saved RFM cluster results to {RFM_CSV}")
    profile_clusters(rfm)
    plot_clusters(rfm)


if __name__ == "__main__":
    main()
