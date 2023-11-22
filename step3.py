import numpy as np
from sklearn.cluster import KMeans, AgglomerativeClustering
from scipy.cluster.hierarchy import linkage, dendrogram, fcluster
from scipy.spatial import distance
import matplotlib.pyplot as plt

# Step 1: Load Hyperspectral Image and Voronoi Nodes
hyperspectral_image = np.load('../Assets/030907-20x-roi4.npy')
F=np.load('../Assets/F.npy')
voronoi_nodes = np.load('../Assets/voronoi_nodes.npy')

# Step 2: Clustering
# Replace this with your specific clustering algorithm and parameters
kmeans = KMeans(n_clusters=2)#.fit(F)  # or AgglomerativeClustering(...)
hyperspectral_labels = kmeans.fit_predict(F)
print(hyperspectral_labels)

# Step 3: Hierarchical Clustering
Z = linkage(F, method='average')  # You can choose a different linkage method
dendrogram(Z)
plt.title('Dendrogram for Hierarchical Clustering')
plt.xlabel('Sample Index')
plt.ylabel('Distance')
plt.show()

# Based on the dendrogram, choose a distance threshold or number of clusters
# For example, you can visually inspect the dendrogram and find a height that represents the desired number of clusters
# Or, use the fcluster function to automatically determine clusters based on a distance threshold

# Example using fcluster
# Replace 'threshold' with your chosen distance threshold
threshold = 7  # Adjust this based on the dendrogram
hyperspectral_labels = fcluster(Z, t=threshold)
# Replace this with your specific hierarchical clustering method and parameters
# You may use scipy.cluster.hierarchy.linkage and scipy.cluster.hierarchy.fcluster functions
# Example: Z = linkage(hyperspectral_image, method='average')
#          hyperspectral_labels = fcluster(Z, t=...)

# Step 4: Number of Classes
# Vary the number of classes and repeat clustering if needed


# Step 5: Pixel Classification
# Concatenate classes for each pixel
# Replace this with your actual pixel data
print("Size of hyperspectral_labels:", hyperspectral_labels.size)

cluster_labels_2d = hyperspectral_labels.reshape(hyperspectral_image.shape[:2])

# Now 'cluster_labels_2d' contains the cluster labels for each pixel in your hyperspectral image
# You can use these labels for further analysis or visualization

# Example: Display the segmented image
plt.imshow(cluster_labels_2d, cmap='viridis')  # Adjust the cmap based on your preferences
plt.title('Pixel Classification')
plt.colorbar()
plt.show()

# Step 6: Multi-partition Matrix
# Replace this with the actual construction of the multi-partition matrix
multi_partition_matrix = np.array([...])

# Step 7: Strong Patterns
def find_strong_patterns(multi_partition_matrix):
    strong_patterns = []
    for i in range(multi_partition_matrix.shape[0]):
        unique_patterns = np.unique(multi_partition_matrix[i], axis=0)
        strong_patterns.append(unique_patterns)
    return strong_patterns

# Step 8: Pattern Search
strong_patterns = find_strong_patterns(multi_partition_matrix)

# Print or further process the results as needed
print("Strong Patterns:")
for i, pattern in enumerate(strong_patterns):
    print(f"Pixel {i}: {pattern}")
