'''
Task 1: import PyTorch
Task 2: Generate input data
Task 3: Call the API torch.linalg.eigh
torch.linalg.eigh(input, UPLO='L')
'''
import torch
input = torch.randn(3, 3)
(eigenvalues, eigenvectors) = torch.linalg.eigh(input, UPLO='U')
print('eigenvalues: ', eigenvalues)
print('eigenvectors: ', eigenvectors)