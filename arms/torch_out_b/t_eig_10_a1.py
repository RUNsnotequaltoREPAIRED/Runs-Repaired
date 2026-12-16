"""
Task 1: import PyTorch
Task 2: Generate input data
Task 3: Call the API torch.eig
torch.eig(input, eigenvectors=False, *, out=None)
"""
import torch
input = torch.randn(3, 3)
print(input)
eigenvalues, eigenvectors = torch.linalg.eig(input)
print(eigenvalues)
print(eigenvectors)
eigenvalues = torch.linalg.eigvals(input)
print(eigenvalues)