'''
Task 1: import PyTorch
Task 2: Generate input data
Task 3: Call the API torch.linalg.lstsq
torch.linalg.lstsq(A, B, *, rcond=None, driver=None)
'''
import torch
input = torch.randn(10, 20, requires_grad=True)
A = torch.randn(10, 10)
torch.linalg.lstsq(A, input)