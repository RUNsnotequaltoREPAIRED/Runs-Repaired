"""
Task 1: import PyTorch
Task 2: Generate input data
Task 3: Call the API torch.Tensor.lstsq
torch.Tensor.lstsq(_input_tensor, A)
"""
import torch
A = torch.randn(3, 2)
b = torch.randn(3)
x = torch.linalg.lstsq(A, b).solution
print('x is: ', x)