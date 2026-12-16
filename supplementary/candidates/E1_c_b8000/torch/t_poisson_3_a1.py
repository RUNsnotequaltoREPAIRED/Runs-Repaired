import torch
input = torch.rand(1, 1)
print('Input: ', input)
output = torch.poisson(input)
print('Output: ', output)