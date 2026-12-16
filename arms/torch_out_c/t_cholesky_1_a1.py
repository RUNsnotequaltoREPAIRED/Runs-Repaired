"""
Task 1: import PyTorch
Task 2: Generate input data
Task 3: Call the API torch.cholesky
torch.cholesky(input, upper=False, *, out=None)
"""
import torch
input = torch.Tensor([[4, 12, -16], [12, 37, -43], [-16, -43, 98]])
print(input)
output = torch.linalg.cholesky(input)
print(output)