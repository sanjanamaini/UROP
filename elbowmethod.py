import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

# Load your hyperspectral image
hyperspectral_image = np.load('../Assets/F.npy')

# Define a range of cluster numbers to try
cluster_range = range(1, 20)  # Try clusters from 1 to 10

# Fit KMeans for each cluster number and record the inertia (sum of squared distances)
inertia_values = []
for n_clusters in cluster_range:
    kmeans = KMeans(n_clusters=n_clusters)
    kmeans.fit(hyperspectral_image)
    inertia_values.append(kmeans.inertia_)

# Plot the Elbow Curve
plt.plot(cluster_range, inertia_values, marker='o')
plt.title('Elbow Method for Optimal Clusters')
plt.xlabel('Number of Clusters')
plt.ylabel('Sum of Squared Distances (Inertia)')
plt.show()
