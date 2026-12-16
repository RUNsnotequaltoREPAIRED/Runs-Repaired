"""
Task 1: import PyTorch
Task 2: Generate input data
Task 3: Call the API torch.matrix_rank
torch.matrix_rank(input, tol=None, symmetric=False, *, out=None)
"""
import torch
if True:
    input = torch.randn(3, 3)
    print('Input data: ', input)
    output = torch.linalg.matrix_rank(input)
    print('Output: ', output)