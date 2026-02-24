from sklearn.cluster import AgglomerativeClustering
from scipy.cluster.hierarchy import linkage, dendrogram
import matplotlib.pyplot as plt

def plot_dendrogram(X_scaled, save_path=None):
    linked = linkage(X_scaled, method='ward')

    plt.figure(figsize=(8,5))
    dendrogram(linked)
    plt.title("Dendrogram")

    if save_path:
        plt.savefig(save_path)

    plt.show()

    return linked

def run_hierarchical(X_scaled, k=5):
    hc = AgglomerativeClustering(n_clusters=k, linkage='ward')
    labels = hc.fit_predict(X_scaled)
    return labels