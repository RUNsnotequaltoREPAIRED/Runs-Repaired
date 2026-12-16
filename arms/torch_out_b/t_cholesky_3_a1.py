"""
Task 1: import PyTorch
Task 2: Generate input data
Task 3: Call the API torch.cholesky
torch.cholesky(input, upper=False, *, out=None)
"""
import torch
input_data = torch.Tensor([[4, 12, -16], [12, 37, -43], [-16, -43, 98]])
torch.linalg.cholesky(input_data)