import numpy as np
from sklearn.cluster import KMeans, AgglomerativeClustering

# Function to perform clustering for a given pixel
def perform_clustering(pixel_values, num_clusters):
    kmeans = KMeans(n_clusters=num_clusters, init='k-means++', random_state=42)
    hierarchical = AgglomerativeClustering(n_clusters=num_clusters, linkage='average')
    
    kmeans_labels = kmeans.fit_predict(pixel_values.reshape(-1, 1))
    hierarchical_labels = hierarchical.fit_predict(pixel_values.reshape(-1, 1))

    return kmeans_labels, hierarchical_labels

# Function to create multi-partition matrix for a pixel
def create_multi_partition_matrix(pixel_values, num_clusters):
    kmeans_labels, hierarchical_labels = perform_clustering(pixel_values, num_clusters)
    return np.column_stack((kmeans_labels, hierarchical_labels))

# Function to find strong patterns
def find_strong_patterns(multi_partition_matrix):
    unique_patterns = np.unique(multi_partition_matrix, axis=0)
    strong_patterns = []

    for pattern in unique_patterns:
        indices = np.all(multi_partition_matrix == pattern, axis=1)
        if np.sum(indices) == len(pattern):
            strong_patterns.append(pattern)

    return strong_patterns

# Main function
def main():
    num_clusters = 3  # Replace with the desired number of clusters

    # Load Voronoi nodes from the .npy file
    voronoi_nodes = np.load('../Assets/voronoi_nodes.npy')

    # Assume your image size is known, replace with actual values
    image_rows, image_cols = 100, 100  # Replace with your actual image size

    # Create multi-partition matrix for all pixels
    multi_partition_matrix = np.zeros((image_rows * image_cols, num_clusters * 2), dtype=int)
    for i in range(image_rows):
        for j in range(image_cols):
            pixel_values = np.array([voronoi_node[2] for voronoi_node in voronoi_nodes])
            multi_partition_matrix[i * image_cols + j, :] = create_multi_partition_matrix(pixel_values, num_clusters).flatten()

    # Find strong patterns
    strong_patterns = find_strong_patterns(multi_partition_matrix)

    # Print or use strong patterns as needed
    print("Strong Patterns:", strong_patterns)

if __name__ == "__main__":
    main()
