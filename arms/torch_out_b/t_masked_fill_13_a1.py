"""
Task 1: import PyTorch
Task 2: Generate input data
Task 3: Call the API torch.Tensor.masked_fill
torch.Tensor.masked_fill(_input_tensor, mask, value)
"""
import torch
input_tensor = torch.randn(4, 4)
mask = torch.tensor([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])
value = 0.0
print('input_tensor:', input_tensor)
print('mask:', mask)
print('value:', value)
output_tensor = input_tensor.masked_fill(mask.bool(), value)
print('output_tensor:', output_tensor)