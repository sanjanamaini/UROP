import numpy as np
from scipy.cluster.hierarchy import linkage, dendrogram
import tensorly as tl
import matplotlib.pyplot as plt
import math
import pandas as pd
from sklearn.cluster import KMeans, AgglomerativeClustering, MeanShift
from scipy.cluster.hierarchy import linkage, dendrogram, fcluster
from scipy.spatial import distance
from mlxtend.frequent_patterns import apriori, association_rules

def center_of_gravity(matrix):
    num_rows = len(matrix)
    num_cols = len(matrix[0]) if num_rows > 0 else 0
    row_sums = [sum(row) for row in matrix]
    col_sums = [sum(col) for col in zip(*matrix)]

    row_means = [row_sum / num_cols for row_sum in row_sums]
    col_means = [col_sum / num_rows for col_sum in col_sums]

    # Step 3: Centroid Coordinates
    centroid = (sum(row_means) / num_rows, sum(col_means) / num_cols)

    return centroid

def prepareSu(Ed):
    Z = Ed.flatten()
    Su = sorted(set(Z))
    return Z, Su

def prepareF(Ed, Su):
    F = np.zeros_like(Ed, dtype=int)
    for i, value in enumerate(Su):
        F[Ed == value] = i
    return F

def createVoronoiNodes(F, epsilon, p):
    voronoi_nodes = []

    rows, cols = F.shape
    square_size = math.gcd(rows, cols)
    for i in range(0, rows, square_size):
        for j in range(0, cols, square_size):
            stack = [(i, j)]

            while stack:
                print((stack))
                current_i, current_j = stack.pop()
                square = F[current_i:current_i + square_size, current_j:current_j + square_size]

                if square.size == 0:
                    continue

                if not isPure(square, p, epsilon, current_i, current_j, voronoi_nodes, stack):
                    sub_square_size = square_size // 2
                    if sub_square_size > 0:
                        stack.extend([(current_i, current_j),
                                      (current_i + sub_square_size, current_j),
                                      (current_i, current_j + sub_square_size),
                                      (current_i + sub_square_size, current_j + sub_square_size)])
                if (current_i, current_j) in stack:
                    stack.remove((current_i, current_j))
    return voronoi_nodes

def center_of_gravity(matrix):
    num_rows = len(matrix)
    num_cols = len(matrix[0]) if num_rows > 0 else 0
    row_sums = [sum(row) for row in matrix]
    col_sums = [sum(col) for col in zip(*matrix)]

    row_means = [row_sum / num_cols for row_sum in row_sums]
    col_means = [col_sum / num_rows for col_sum in col_sums]

    # Step 3: Centroid Coordinates
    centroid = (sum(row_means) / num_rows, sum(col_means) / num_cols)

    return centroid

def prepareSu(Ed):
    Z = Ed.flatten()
    Su = sorted(set(Z))
    return Z, Su

def prepareF(Ed, Su):
    F = np.zeros_like(Ed, dtype=int)
    for i, value in enumerate(Su):
        F[Ed == value] = i
    return F
def createVoronoiNodes(F, epsilon, p, ne):
    voronoi_nodes = []
    processed_squares = set()  # Initialize an empty set to keep track of processed squares

    rows, cols = F.shape
    square_size = math.gcd(rows, cols)
    for i in range(0, rows, square_size):
        for j in range(0, cols, square_size):
            stack = [(i, j)]

            while stack:
                current_i, current_j = stack.pop()
                square = F[current_i:current_i + square_size, current_j:current_j + square_size]

                if square.size == 0:
                    continue

                if not isPure(square, p, epsilon, current_i, current_j, voronoi_nodes, stack, ne, processed_squares):
                    sub_square_size = square_size // 2
                    if sub_square_size > 0:
                        stack.extend([(current_i, current_j),
                                      (current_i + sub_square_size, current_j),
                                      (current_i, current_j + sub_square_size),
                                      (current_i + sub_square_size, current_j + sub_square_size)])
                if (current_i, current_j) in stack:
                    stack.remove((current_i, current_j))

    return voronoi_nodes

def isPure(square, p, epsilon, i_offset, j_offset, voronoi_nodes, stack, ne, processed_squares):
    if square.size == 0:
        return False

    if square.shape[0] == 1 and square.shape[1] == 1:
        # If the size of the square is 1 and no pure zone is found, leave this branch
        return False

    if ne <= 0:
        return False

    hist_range = (np.min(square), np.max(square))
    hist, _ = np.histogram(square.flatten(), bins=ne, range=hist_range)

    max_frequency = np.max(hist)
    if max_frequency > p * len(square) ** 2:
        # If pure, calculate the center of gravity (Voronoi node) and median value
        cog = center_of_gravity(square)

        # Find the nearest coordinate to the center of gravity
        nearest_i = int(round(cog[0]))
        nearest_j = int(round(cog[1]))

        # Ensure that the nearest coordinate is within the bounds of the square
        nearest_i = max(0, min(nearest_i, square.shape[0] - 1))
        nearest_j = max(0, min(nearest_j, square.shape[1] - 1))

        # Check if the square has already been processed to avoid redundancy
        if (i_offset, j_offset, nearest_i, nearest_j) in processed_squares:
            return False

        median_value = square[nearest_i, nearest_j]

        voronoi_nodes.append((cog[0] + i_offset, cog[1] + j_offset, median_value))
        processed_squares.add((i_offset, j_offset, nearest_i, nearest_j))
        print("found", (cog[0] + i_offset, cog[1] + j_offset))
        return True
    else:
        # If not pure, recursively divide the square into four parts
        sub_square_size = square.shape[0] // 2
        if sub_square_size > 0:
            # Check if the square is no longer divisible into 4 subparts and is a singleton value
            if sub_square_size == 1 and np.unique(square).size == 1:
                if (i_offset, j_offset) in stack:
                    stack.remove((i_offset, j_offset))  # Remove the square from the stack
                return False

            if isPure(square[:sub_square_size, :sub_square_size], p, epsilon, i_offset, j_offset, voronoi_nodes, stack, ne, processed_squares) or \
               isPure(square[:sub_square_size, sub_square_size:], p, epsilon, i_offset, j_offset + sub_square_size,
                      voronoi_nodes, stack, ne, processed_squares) or \
               isPure(square[sub_square_size:, :sub_square_size], p, epsilon, i_offset + sub_square_size, j_offset,
                      voronoi_nodes, stack, ne, processed_squares) or \
               isPure(square[sub_square_size:, sub_square_size:], p, epsilon, i_offset + sub_square_size,
                      j_offset + sub_square_size, voronoi_nodes, stack, ne, processed_squares):
                return True

        return False

epsilon = 0.1
p = 30

En = np.load('../Assets/normalisedMatrix.npy')[:1024][:512]

Ed = (En / epsilon).astype(int)  # Adjust the scaling as needed
Z, Su = prepareSu(Ed)
# print(np.max(Ed))
ne = int((np.max(Ed)-np.min(Ed))/epsilon)
F = prepareF(Ed, Su)
# print(F)
voronoi_nodes = createVoronoiNodes(F, epsilon, p,ne)

print("Voronoi Nodes:", voronoi_nodes, "\n", len(voronoi_nodes))
