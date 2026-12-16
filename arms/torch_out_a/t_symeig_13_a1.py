'''
Task 1: import PyTorch
Task 2: Generate input data
Task 3: Call the API torch.linalg.eigh
torch.linalg.eigh(input, UPLO='U')
'''
import torch
input = torch.randn(3, 3)
print('Input data: \n', input)
(eigenvalues, eigenvectors) = torch.linalg.eigh(input, UPLO='U')
print('Eigenvalues: \n', eigenvalues)
print('Eigenvectors: \n', eigenvectors)