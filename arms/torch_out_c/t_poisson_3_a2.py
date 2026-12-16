'''
Task 1: import PyTorch
Task 2: Generate input data
Task 3: Call the API torch.poisson
torch.poisson(input, generator=None)
'''
import torch
input = torch.rand(1, 1)
print('Input: ', input)
output = torch.poisson(input)
print('Output: ', output)