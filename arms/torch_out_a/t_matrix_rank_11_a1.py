import torch
input = torch.randn(4, 4)
print(torch.linalg.matrix_rank(input))