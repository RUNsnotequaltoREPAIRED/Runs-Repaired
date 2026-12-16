import torch
x = torch.randn(3, 3)
print(x)
print(torch.linalg.matrix_rank(x))