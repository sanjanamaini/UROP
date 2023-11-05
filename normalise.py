import numpy as np

mat=np.load('abundanceMatrix.npy')
min_val=np.min(mat)
max_val=np.max(mat)

normalised_matrix=(mat-min_val)/(max_val-min_val)
np.save('normalisedMatrix.npy',normalised_matrix);
print(normalised_matrix)