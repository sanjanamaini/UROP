#Clone the repository in a folder parallel to a folder named 'Assets' which will contain the tensor.

import numpy as np
import tensorly as tl

tensor=np.load('../Assets/030907-20x-roi4.npy')     #Dimension : M x N x P
factors = tl.decomposition.parafac(tensor, rank=3)

factor_0, factor_1, factor_2 = factors.factors

# print(factor_0.shape)     #Dimension will be M x Rank
# print(factor_1.shape)     #Dimension will be N x Rank
# print(factor_2.shape)     #Dimension will be P x Rank

abundanceMatrix=factor_0@factor_1.T
# print(abundanceMatrix,abundanceMatrix.size)       #If required to print
np.save('../Assets/abundanceMatrix.npy',abundanceMatrix)