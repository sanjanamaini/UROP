import numpy as np
from scipy.spatial import Voronoi, voronoi_plot_2d
import matplotlib.pyplot as plt

# Load data from the external file
original_data = np.load('../Assets/voronoi_nodes.npy')

# Extract the first two elements from each row and create a list of arrays
points = np.array([np.array(row[:2]) for row in original_data])

# Plot the points
# plt.scatter(points[:, 0], points[:, 1])

# Create Voronoi object
vor = Voronoi(points)

# Get Voronoi vertices
vor_vertices = vor.vertices
# print(vor_vertices)

# Get Voronoi regions
vor_regions = vor.regions
print(vor_regions)  # Each sub-list contains the coordinates for the regions

# Use built-in function to plot
fig, ax = plt.subplots()
voronoi_plot_2d(vor, ax=ax, show_vertices=False, line_colors='orange', line_width=2, line_alpha=0.6, point_size=2)

plt.show()
