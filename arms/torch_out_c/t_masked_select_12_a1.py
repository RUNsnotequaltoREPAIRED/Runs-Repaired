"""
Task 1: import PyTorch
Task 2: Generate input data
Task 3: Call the API torch.Tensor.masked_select
torch.Tensor.masked_select(_input_tensor, mask)
"""
import torch
input_tensor = torch.randn(3, 4)
mask = torch.ByteTensor([[0, 0, 1, 0], [1, 0, 1, 0], [0, 1, 1, 0]])
output_tensor = torch.Tensor.masked_select(input_tensor, mask.bool())
print('input_tensor:', input_tensor)
print('mask:', mask)
print('output_tensor:', output_tensor)