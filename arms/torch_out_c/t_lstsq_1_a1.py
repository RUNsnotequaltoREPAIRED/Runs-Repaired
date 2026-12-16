"""
Task 1: import PyTorch
Task 2: Generate input data
Task 3: Call the API torch.lstsq
torch.lstsq(input, A, *, out=None)
"""
import torch
input = torch.randn(10, 20, requires_grad=True)
A = torch.randn(10, 10)
torch.linalg.lstsq(A, input).solution