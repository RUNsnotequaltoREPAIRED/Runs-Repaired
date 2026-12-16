'\nTask 1: import PyTorch\nTask 2: Generate input data\nTask 3: Call the API torch.linalg.cholesky\ntorch.linalg.cholesky(A)\n'
import torch
input = torch.randn(3, 3)
input = input.mm(input.t())
input = input + torch.eye(3) * 1e-2
print(input)
print(torch.linalg.cholesky(input))