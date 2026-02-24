from sklearn.metrics import silhouette_score
from scipy.spatial.distance import pdist
from scipy.cluster.hierarchy import cophenet
import pandas as pd

def compute_silhouette(X_scaled, labels):
    return silhouette_score(X_scaled, labels)

def compute_cophenetic(linked, X_scaled):
    distance_matrix = pdist(X_scaled)
    coph_corr, _ = cophenet(linked, distance_matrix)
    return coph_corr

def save_results(sil_kmeans, sil_hc, coph_corr, path):
    results = pd.DataFrame({
        "Metric": ["Silhouette Score", "Cophenetic Correlation"],
        "K-Means": [sil_kmeans, "-"],
        "Hierarchical": [sil_hc, coph_corr]
    })
    results.to_csv(path, index=False)
    return results