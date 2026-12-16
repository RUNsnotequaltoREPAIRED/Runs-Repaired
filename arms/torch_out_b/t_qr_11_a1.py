"""
Task 1: import PyTorch
Task 2: Generate input data
Task 3: Call the API torch.qr
torch.qr(input, some=True, *, out=None)
"""
import torch
print('Task 1: import PyTorch')
print('Task 2: Generate input data')
input = torch.randn(4, 4)
print('Input: \n', input)
print('Task 3: Call the API torch.qr')
q, r = torch.linalg.qr(input)
print('Q: \n', q)
print('R: \n', r)