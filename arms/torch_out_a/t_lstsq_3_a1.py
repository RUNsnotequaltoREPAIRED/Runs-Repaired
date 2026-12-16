"""
Task 1: import PyTorch
Task 2: Generate input data
Task 3: Call the API torch.linalg.lstsq
torch.linalg.lstsq(A, b).solution
"""
import torch
A = torch.randn(3, 2)
b = torch.randn(3)
x = torch.linalg.lstsq(A, b).solution
print('x is: ', x)