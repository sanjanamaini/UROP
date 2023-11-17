import numpy as np
import matplotlib.pyplot as plt
import math

conc = {}

# calculate threshold value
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

def createSquares(F, epsilon, p):
    rows, cols = F.shape
    square_size = math.gcd(rows, cols)
    print(square_size)

    for i in range(0, rows, square_size):
        for j in range(0, cols, square_size):
            # Extract a square
            square = F[i:i + square_size, j:j + square_size]

            # Check if the square is pure or not
            if not isPure(square, p, epsilon):
                # If not pure, divide the square into 4 and recursively call createSquares
                sub_square_size = square_size // 2
                for m in range(2):
                    for n in range(2):
                        sub_square = F[i + m * sub_square_size:i + (m + 1) * sub_square_size,
                                      j + n * sub_square_size:j + (n + 1) * sub_square_size]
                        createSquares(sub_square, epsilon, p)
            else:
                # If pure, call getHistogram
                getHistogram(square, epsilon, p)


def isPure(square, p, epsilon):
    ne = int((np.max(square) - np.min(square)) / epsilon)
    hist, _ = np.histogram(square.flatten(), bins=ne, range=(np.min(square), np.max(square)))
    max_frequency = np.max(hist)
    return p * max_frequency > len(square) ** 2


def getHistogram(square, epsilon, p):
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

    voronoi_nodes = []
    if p * max_frequency > len(square) ** 2:
        conc.update({max_value: max_frequency})
        # print(max_frequency, max_value)

    # for key, value in hist_dict.items():      //if you want to see corresponding frequency to each value
    #     if value > 0:
    #         # print(f"Value: {key}, Frequency: {value}")
    #         pass


def findFrequency(value_to_lookup, hist_dict):
    frequency = hist_dict.get(value_to_lookup, 0)  # 0 is the default value if the key is not found
    print(f"Frequency of {value_to_lookup}: {frequency}")


def main():
    epsilon = 0.01
    p = 90

    En = np.load('../Assets/normalisedMatrix.npy')
    Ed = En // epsilon
    Z, Su = prepareSu(Ed)
    F = prepareF(Ed, Su)
    createSquares(F,epsilon,p)
    print(conc,len(conc))
    # for i in dic

if __name__ == "__main__":
    main()
