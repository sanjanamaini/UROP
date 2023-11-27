import numpy as np
from sklearn.cluster import KMeans, AgglomerativeClustering
from scipy.cluster.hierarchy import linkage, dendrogram, fcluster
from scipy.spatial import distance
import matplotlib.pyplot as plt

# Step 1: Load Hyperspectral Image and Voronoi Nodes
hyperspectral_image = np.load('../Assets/030907-20x-roi4.npy')
F=np.load('../Assets/F.npy')
voronoi_nodes = np.load('../Assets/voronoi_nodes.npy')

# Step 2: Clustering with KMeans
kmeans=KMeans(n_clusters=2)
kmeans.fit(F)
labels=kmeans.predict(F)

#for i, label in enumerate(labels):
 #   print(f"Point {F[i]} is assigned to cluster {label}")

print(labels)
print((kmeans.cluster_centers_),kmeans.cluster_centers_.shape)