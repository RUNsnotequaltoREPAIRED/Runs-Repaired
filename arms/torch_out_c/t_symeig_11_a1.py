"""
Task 1: import PyTorch
Task 2: Generate input data
Task 3: Call the API torch.symeig
torch.symeig(input, eigenvectors=False, upper=True, *, out=None)
"""
import torch
input = torch.randn(3, 3)
input = input + input.t()
print('Input data: ', input)
eigenvalues, eigenvectors = torch.linalg.eigh(input)
print('Eigenvalues: ', eigenvalues)
print('Eigenvectors: ', eigenvectors)