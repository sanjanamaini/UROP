import numpy as np
import matplotlib.pyplot as plt
import math

conc = {}


def threshold(purity):
    return purity


def prepareSu(Ed):
    Z = Ed.flatten()
    Su = sorted(set(Z))
    return Z, Su


def prepareF(Ed, Su):
    F = np.zeros_like(Ed, dtype=int)
    for i, value in enumerate(Su):
        F[Ed == value] = i
    return F


def createSquares(F, epsilon, p, i_offset=0, j_offset=0, voronoi_nodes=None):
    if voronoi_nodes is None:
        voronoi_nodes = []

    rows, cols = F.shape
    square_size = math.gcd(rows, cols)

    for i in range(0, rows, square_size):
        for j in range(0, cols, square_size):
            square = F[i:i + square_size, j:j + square_size]

            if not isPure(square, p, epsilon, i + i_offset, j + j_offset, voronoi_nodes):
                sub_square_size = square_size // 2
                createSquares(square, epsilon, p, i + i_offset, j + j_offset, voronoi_nodes)
            else:
                getHistogram(square, epsilon, p, i + i_offset, j + j_offset, voronoi_nodes)


def isPure(square, p, epsilon, i_offset, j_offset, voronoi_nodes):
    ne = int((np.max(square) - np.min(square)) / epsilon)
    hist, _ = np.histogram(square.flatten(), bins=ne, range=(np.min(square), np.max(square)))
    max_frequency = np.max(hist)

    if p * max_frequency > len(square) ** 2:
        # If pure, calculate the center of gravity (Voronoi node) and median value
        total_sum = np.sum(square)
        i_indices, j_indices = np.indices(square.shape)
        i_center = np.sum(i_indices * square) / total_sum if total_sum != 0 else 0
        j_center = np.sum(j_indices * square) / total_sum if total_sum != 0 else 0

        # Find the values corresponding to the maximum value from the histogram
        max_value = np.argmax(hist)
        values = square[square == max_value]

        # Check if values array is not empty
        if len(values) > 0:
            # Calculate the median value as described in Equation (9)
            median_value = np.median(values)
        else:
            median_value = 0

        voronoi_nodes.append((i_center + i_offset, j_center + j_offset, median_value))

        return True
    else:
        return False



def getHistogram(square, epsilon, p, i_offset, j_offset, voronoi_nodes):
    ne = int((np.max(square) - np.min(square)) / epsilon)
    hist, bins_edge = np.histogram(square.flatten(), bins=ne, range=(np.min(square), np.max(square)))
    hist_dict = {}

    # plt.hist(square.flatten(), bins=ne, range=(np.min(square), np.max(square)))
    # plt.title("Histogram")
    # plt.xlabel("Value")
    # plt.ylabel("Frequency")

    max_frequency = 0
    max_value = 0
    for value, count in zip(bins_edge, hist):
        hist_dict[value] = count
        if count > max_frequency:
            max_frequency = count
            max_value = value

    is_pure = isPure(square, p, epsilon, i_offset, j_offset, voronoi_nodes)

    if is_pure:
        conc.update({max_value: max_frequency})


def main():
    epsilon = 0.01
    p = 90

    En = np.load('../Assets/normalisedMatrix.npy')
    Ed = En // epsilon
    Z, Su = prepareSu(Ed)
    F = prepareF(Ed, Su)
    np.save('../Assets/F.npy',F)
    voronoi_nodes = []  # List to store Voronoi nodes
    createSquares(F, epsilon, p, voronoi_nodes=voronoi_nodes)

    print(conc, len(conc))
    print("Voronoi Nodes:", voronoi_nodes)
    np.save('../Assets/voronoi_nodes.npy', voronoi_nodes)


if __name__ == "__main__":
    main()
