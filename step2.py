import numpy as np
import matplotlib.pyplot as plt

#calculate threshold value
def threshold(purity):
    return purity

epsilon=0.01
En=np.load('../Assets/normalisedMatrix.npy')
Ed=En/epsilon

Ed=np.round(Ed).astype(int) #optional

Z=Ed.flatten()

Su=set(Z)
Su=sorted(Su)

F = np.zeros_like(Ed, dtype=int)

for i, value in enumerate(Su):
    F[Ed == value] = i


ne=int((np.max(Ed)-np.min(Ed))/epsilon)

# print(np.max(Ed),np.min(Ed),ne)

# hist, bins = np.histogram(Z, bins=ne, range=(np.min(Ed), np.max(Ed)))
# print(len(hist), len(bins))
plt.hist(Z, bins=ne, range=(np.min(Ed), np.max(Ed)))  # Added a closing parenthesis here
hist, bins = np.histogram(Z, bins=ne, range=(np.min(Ed), np.max(Ed)))

hist_dict = {}
for value, count in zip(bins, hist):
    hist_dict[value] = count

# Now, hist_dict contains the mapping of values to their frequencies in the histogram

# You can print the dictionary to see the results
for key, value in hist_dict.items():
    if value>0:
        print(f"Value: {key}, Frequency: {value}")
    

# If you want to access the frequency of a specific value, you can do so using hist_dict
# value_to_lookup = 42  # Change this to the value you want to look up
frequency = hist_dict.get(value_to_lookup, 0)  # 0 is the default value if the key is not found
print(f"Frequency of {value_to_lookup}: {frequency}")


plt.title("Histogram")
plt.xlabel("Value")
plt.ylabel("Frequency")
plt.show()



# H=
# H, nee = np.histogram(F)
# plt.stairs(H, ne)

# print(H)
# print(ne)
# H,neee=np.histogram(F,bins=ne)
# plt.stairs(H, neee)
# print(H)
# print(ne)
p = 30
