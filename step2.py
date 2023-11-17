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

            if not isPure(square, p, epsilon):
                sub_square_size = square_size // 2
                createSquares(square, epsilon, p, i + i_offset, j + j_offset, voronoi_nodes)
            else:
                getHistogram(square, epsilon, p, i + i_offset, j + j_offset, voronoi_nodes)


def isPure(square, p, epsilon):
    ne = int((np.max(square) - np.min(square)) / epsilon)
    hist, _ = np.histogram(square.flatten(), bins=ne, range=(np.min(square), np.max(square)))
    max_frequency = np.max(hist)
    return p * max_frequency > len(square) ** 2


def getHistogram(square, epsilon, p, i_offset, j_offset, voronoi_nodes):
    ne = int((np.max(square) - np.min(square)) / epsilon)
    plt.hist(square.flatten(), bins=ne, range=(np.min(square), np.max(square)))
    hist, bins_edge = np.histogram(square.flatten(), bins=ne, range=(np.min(square), np.max(square)))
    hist_dict = {}
    plt.title("Histogram")
    plt.xlabel("Value")
    plt.ylabel("Frequency")

    max_frequency = 0
    max_value = 0
    for value, count in zip(bins_edge, hist):
        hist_dict[value] = count
        if count > max_frequency:
            max_frequency = count
            max_value = value

    if p * max_frequency > len(square) ** 2:
        conc.update({max_value: max_frequency})

        total_sum = np.sum(square)
        i_indices, j_indices = np.indices(square.shape)
        i_center = np.sum(i_indices * square) / total_sum
        j_center = np.sum(j_indices * square) / total_sum

        voronoi_nodes.append((i_center + i_offset, j_center + j_offset))


def main():
    epsilon = 0.01
    p = 90

    En = np.load('../Assets/normalisedMatrix.npy')
    Ed = En // epsilon
    Z, Su = prepareSu(Ed)
    F = prepareF(Ed, Su)

    voronoi_nodes = []  # List to store Voronoi nodes
    createSquares(F, epsilon, p, voronoi_nodes=voronoi_nodes)

    print(conc, len(conc))
    print("Voronoi Nodes:", voronoi_nodes)


if __name__ == "__main__":
    main()
