from src.load_data import load_dataset, select_features
from src.preprocessing import scale_features
from src.kmeans_model import elbow_method, run_kmeans
from src.hierarchical_model import plot_dendrogram, run_hierarchical
from src.evaluation import compute_silhouette, compute_cophenetic, save_results
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import os

# สร้างโฟลเดอร์ผลลัพธ์
os.makedirs("figures", exist_ok=True)
os.makedirs("results", exist_ok=True)

# 1. โหลดข้อมูล
df = load_dataset("data/Mall_Customers.csv")
X = select_features(df)

# 2. Scaling
X_scaled, scaler = scale_features(X)

# 3. Elbow
elbow_method(X_scaled, save_path="figures/elbow_plot.png")

# 4. K-Means หาค่า k ที่ดี

best_k = 2
best_score = -1

for k in range(2, 11):
    kmeans = KMeans(n_clusters=k, random_state=42)
    labels = kmeans.fit_predict(X_scaled)
    score = silhouette_score(X_scaled, labels)
    print(f"k={k}, Silhouette={score}")

    if score > best_score:
        best_score = score
        best_k = k
# k ที่ดีที่สุด
k = best_k
labels_kmeans, kmeans = run_kmeans(X_scaled, k)
print("Best k:", best_k)

# 5. Hierarchical
linked = plot_dendrogram(X_scaled, save_path="figures/dendrogram.png")
labels_hc = run_hierarchical(X_scaled, k)

# 6. Evaluation
sil_kmeans = compute_silhouette(X_scaled, labels_kmeans)
sil_hc = compute_silhouette(X_scaled, labels_hc)
coph_corr = compute_cophenetic(linked, X_scaled)

print("Silhouette (K-Means):", sil_kmeans)
print("Silhouette (Hierarchical):", sil_hc)
print("Cophenetic Correlation:", coph_corr)

# 7. Save results
results = save_results(sil_kmeans, sil_hc, coph_corr, "results/evaluation_metrics.csv")
print(results)

# 8. Scatter plot
plt.figure()
plt.scatter(X_scaled[:,0], X_scaled[:,1], c=labels_kmeans)
plt.title("K-Means Clustering")
plt.savefig("figures/kmeans_scatter.png")
plt.show()