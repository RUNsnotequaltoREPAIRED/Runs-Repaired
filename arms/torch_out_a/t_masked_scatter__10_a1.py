'''
Task 1: import PyTorch
Task 2: Generate input data
Task 3: Call the API torch.Tensor.masked_scatter_
torch.Tensor.masked_scatter_(_input_tensor, mask, source
'''
import torch
import numpy as np
input_tensor = torch.rand(4, 4)
print(input_tensor)
mask = torch.tensor([[0, 0, 1, 0], [0, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=torch.bool)
print(mask)
source = torch.rand(4)
print(source)
torch.Tensor.masked_scatter_(input_tensor, mask, source)
print(input_tensor)