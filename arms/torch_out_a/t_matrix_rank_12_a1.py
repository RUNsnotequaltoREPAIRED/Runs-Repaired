import torch
input = torch.randn(3, 4)
rank = torch.linalg.matrix_rank(input)
print('Rank of the matrix is: ', rank)