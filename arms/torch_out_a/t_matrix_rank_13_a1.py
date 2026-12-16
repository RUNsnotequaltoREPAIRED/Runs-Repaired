import torch
input = torch.randn(3, 3)
print('Input: ', input)
rank = torch.linalg.matrix_rank(input)
print('Rank: ', rank)