import numpy as np
import tensorly as tl
import matplotlib.pyplot as plt

M=np.load("abundanceMatrix.npy")

Mo=np.load("030907-20x-roi4.npy")

plt.imshow(M)
# print(tl.parafac2_tensor(M))
print('\n\n')
print(Mo)