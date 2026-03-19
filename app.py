import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

# Load dataset
data = pd.read_csv("Mall_Customers.csv")

print("Dataset Preview:")
print(data.head())

# Select relevant columns (Annual Income & Spending Score)
X = data[['Annual Income (k$)', 'Spending Score (1-100)']]

# -------------------------------
# Elbow Method
# -------------------------------
wcss = []

for i in range(1, 11):
    kmeans = KMeans(n_clusters=i, init='k-means++', random_state=42)
    kmeans.fit(X)
    wcss.append(kmeans.inertia_)

# Plot Elbow Graph
plt.figure()
plt.plot(range(1, 11), wcss)
plt.title('Elbow Method')
plt.xlabel('Number of Clusters')
plt.ylabel('WCSS')
plt.show()

# -------------------------------
# Apply KMeans
# -------------------------------
kmeans = KMeans(n_clusters=5, init='k-means++', random_state=42)
clusters = kmeans.fit_predict(X)

# Add cluster column
data['Cluster'] = clusters

# -------------------------------
# Visualization
# -------------------------------
plt.figure()

for i in range(5):
    plt.scatter(
        X[clusters == i]['Annual Income (k$)'],
        X[clusters == i]['Spending Score (1-100)'],
        label=f'Cluster {i}'
    )

# Plot centroids
plt.scatter(
    kmeans.cluster_centers_[:, 0],
    kmeans.cluster_centers_[:, 1],
    s=200,
    c='black',
    label='Centroids'
)

plt.title('Customer Segmentation')
plt.xlabel('Annual Income')
plt.ylabel('Spending Score')
plt.legend()
plt.show()