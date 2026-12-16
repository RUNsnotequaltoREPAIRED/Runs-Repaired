"""
Task 1: import PyTorch
Task 2: Generate input data
Task 3: Call the API torch.Tensor.masked_fill
torch.Tensor.masked_fill(_input_tensor, mask, value)
"""
import torch
input_tensor = torch.rand(3, 3)
mask = torch.tensor([[0, 0, 1], [0, 1, 0], [1, 0, 0]])
value = -1
output_tensor = input_tensor.masked_fill(mask.bool(), value)
print(output_tensor)