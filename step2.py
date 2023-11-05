import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import Normalizer

epsilon=0.01
En=np.load('normalizedMatrix.npy')
Ed=En/epsilon

Ed=np.round(Ed).astype(int) #optional

print(En.shape,Ed.shape)

Z=Ed.flatten()

Su=set(Z)
Su=sorted(Su)

print(Z.shape,len(Su))

F = np.zeros_like(Ed, dtype=int)

for i, value in enumerate(Su):
    F[Ed == value] = i

print(F,F.shape)

ne=int((np.max(Ed)-np.min(Ed))/epsilon)

print(ne)

# H, nee = np.histogram(F)
# plt.stairs(H, ne)

# print(H)
# print(ne)
H,neee=np.histogram(F,bins=ne)
plt.stairs(H, neee)
print(H)
print(ne)
p = 30
