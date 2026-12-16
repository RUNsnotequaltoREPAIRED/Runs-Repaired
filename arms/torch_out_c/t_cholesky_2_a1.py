"""
Task 1: import PyTorch
Task 2: Generate input data
Task 3: Call the API torch.cholesky
torch.cholesky(input, upper=False, *, out=None)
"""
import torch
input = torch.randn(3, 3)
input = input.mm(input.t())
print(input)
print(torch.linalg.cholesky(input))