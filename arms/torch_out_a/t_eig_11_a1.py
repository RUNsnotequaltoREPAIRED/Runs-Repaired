"""
Task 1: import PyTorch
Task 2: Generate input data
Task 3: Call the API torch.eig
torch.eig(input, eigenvectors=False, *, out=None)
"""
import torch
input = torch.randn(3, 3, requires_grad=True)
print('input: ', input)
(eigen_value, eigen_vector) = torch.linalg.eig(input)
print('eigen_value: ', eigen_value)
print('eigen_vector: ', eigen_vector)
eigen_value = torch.linalg.eigvals(input)
print('eigen_value: ', eigen_value)
"""
Task 4: Call the API torch.eig
torch.eig(a, eigenvectors=False, *, out=None)
"""
input = torch.randn(3, 3, requires_grad=True)
print('input: ', input)
(eigen_value, eigen_vector) = torch.linalg.eig(input)
print('eigen_value: ', eigen_value)
print('eigen_vector: ', eigen_vector)
eigen_value = torch.linalg.eigvals(input)
print('eigen_value: ', eigen_value)