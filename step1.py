import numpy as np
import tensorly as tl

tensor=np.load('030907-20x-roi4.npy')
factors = tl.decomposition.parafac(tensor, rank=3)

factor_0, factor_1, factor_2 = factors.factors

print(factor_0.shape)
print(factor_1.shape)
print(factor_2.shape)

abundanceMatrix=factor_0@factor_1.T
print(abundanceMatrix,abundanceMatrix.size)
np.save('abundanceMatrix.npy',abundanceMatrix)