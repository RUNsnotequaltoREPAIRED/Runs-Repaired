import torch
input = torch.randn(1, 1).abs()
print('Input: ', input)
output = torch.poisson(input)
print('Output: ', output)