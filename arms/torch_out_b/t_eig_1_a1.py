"""
Task 1: import PyTorch
Task 2: Generate input data
Task 3: Call the API torch.eig
torch.eig(input, eigenvectors=False, *, out=None)
"""
import torch
input = torch.randn(2, 2)
print(input)
eigen_values, eigen_vectors = torch.linalg.eig(input)
print(eigen_values)
print(eigen_vectors)
eigen_values = torch.linalg.eigvals(input)
print(eigen_values)