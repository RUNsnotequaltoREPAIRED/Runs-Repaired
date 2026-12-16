"""
Task 1: import PyTorch
Task 2: Generate input data
Task 3: Call the API torch.Tensor.masked_fill_
torch.Tensor.masked_fill_(_input_tensor, mask, value
"""
import torch
input_tensor = torch.randn(4, 4)
mask = torch.ByteTensor([[0, 0, 0, 0], [1, 1, 1, 1], [0, 0, 0, 0], [1, 1, 1, 1]])
value = -1
input_tensor.masked_fill_(mask.bool(), value)
print('Input Tensor: \n', input_tensor)