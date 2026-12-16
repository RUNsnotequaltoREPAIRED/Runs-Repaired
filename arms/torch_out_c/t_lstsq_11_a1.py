"""
Task 1: import PyTorch
Task 2: Generate input data
Task 3: Call the API torch.lstsq
torch.lstsq(input, A, *, out=None)
"""
import torch
print(torch.__version__)
A = torch.rand(3, 3)
b = torch.rand(3, 1)
x = torch.linalg.lstsq(A, b).solution
print(x)