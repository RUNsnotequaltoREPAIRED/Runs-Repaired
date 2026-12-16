"""
Task 1: import PyTorch
Task 2: Generate input data
Task 3: Call the API torch.eig
torch.eig(input, eigenvectors=False, *, out=None)
"""
import torch
input_data = torch.randn(3, 3)
print('Input data:\n', input_data)
eigen_values, eigen_vectors = torch.linalg.eig(input_data)
print('Eigen values: ', eigen_values)
print('Eigen vectors: ', eigen_vectors)