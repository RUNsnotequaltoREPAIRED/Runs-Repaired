"""
Task 1: import PyTorch
Task 2: Generate input data
Task 3: Call the API torch.qr
torch.qr(input, some=True, *, out=None)
"""
import torch
print('Task 1: import PyTorch')
print('Task 2: Generate input data')
input_data = torch.randn(3, 5)
print('Input data: ', input_data)
print('Task 3: Call the API torch.qr')
q, r = torch.linalg.qr(input_data)
print('Q: ', q)
print('R: ', r)