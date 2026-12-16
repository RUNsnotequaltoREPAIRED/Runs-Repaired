"""
Task 1: import PyTorch
Task 2: Generate input data
Task 3: Call the API torch.cholesky
torch.cholesky(input, upper=False, *, out=None)
"""
import torch
A = torch.rand(3, 3)
A = A.mm(A.t())
print(A)
L = torch.linalg.cholesky(A)
print(L)
print(L.mm(L.t()))