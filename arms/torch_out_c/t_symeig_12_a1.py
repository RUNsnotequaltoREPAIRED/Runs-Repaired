"""
Task 1: import PyTorch
Task 2: Generate input data
Task 3: Call the API torch.symeig
torch.symeig(input, eigenvectors=False, upper=True, *, out=None)
"""
import torch
A = torch.tensor([[1, 2, 3], [2, 4, 5], [3, 5, 6]], dtype=torch.float32)
eigenvalues, eigenvectors = torch.linalg.eigh(A)
print(eigenvalues)
print(eigenvectors)
eigenvalues = torch.linalg.eigvalsh(A)
print(eigenvalues)