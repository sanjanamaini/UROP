import numpy as np
import matplotlib.pyplot as plt

# calculate threshold value
def threshold(purity):
    return purity

epsilon = 0.01

def prepareSu(Ed):
    Z = Ed.flatten()
    Su = sorted(set(Z))
    return Z, Su

def prepareF(Ed, Su):
    F = np.zeros_like(Ed, dtype=int)
    for i, value in enumerate(Su):
        F[Ed == value] = i

    return F

def getHistogram(Ed, epsilon, Z):
    ne = int((np.max(Ed) - np.min(Ed)) / epsilon)
    plt.hist(Z, bins=ne, range=(np.min(Ed), np.max(Ed)))
    hist, bins = np.histogram(Z, bins=ne, range=(np.min(Ed), np.max(Ed)))
    hist_dict = {}
    plt.title("Histogram")
    plt.xlabel("Value")
    plt.ylabel("Frequency")
    plt.show()

    for value, count in zip(bins, hist):
        hist_dict[value] = count

    for key, value in hist_dict.items():
        if value > 0:
            print(f"Value: {key}, Frequency: {value}")

def findFrequency(value_to_lookup, hist_dict):
    frequency = hist_dict.get(value_to_lookup, 0)  # 0 is the default value if the key is not found
    print(f"Frequency of {value_to_lookup}: {frequency}")

p = 30

def main():
    En = np.load('../Assets/normalisedMatrix.npy')
    Ed = En // epsilon
    Z, Su = prepareSu(Ed)
    F = prepareF(Ed, Su)
    getHistogram(Ed, epsilon, Z)
    findFrequency(42)


if __name__ == "__main__":
    main()