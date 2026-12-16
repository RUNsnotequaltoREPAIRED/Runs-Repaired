"""
Task 1: import PyTorch
Task 2: Generate input data
Task 3: Call the API torch.qr
torch.qr(input, some=True, *, out=None)
"""
import torch
input_data = torch.Tensor([[1, 2, 3], [4, 5, 6]])
q, r = torch.linalg.qr(input_data)
print('Q: ', q)
print('R: ', r)