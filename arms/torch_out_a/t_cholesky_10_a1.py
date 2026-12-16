'''
Task 1: import PyTorch
Task 2: Generate input data
Task 3: Call the API torch.linalg.cholesky
torch.linalg.cholesky(input, *, out=None)
'''
import torch
input = torch.randn(3, 3)
input = (input @ input.t())
output = torch.linalg.cholesky(input)
print('output: ', output)
print('output.t() @ output: ', (output.t() @ output))