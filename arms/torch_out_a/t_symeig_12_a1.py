'\nTask 1: import PyTorch\nTask 2: Generate input data\nTask 3: Call the API torch.symeig\ntorch.symeig(input, eigenvectors=False, upper=True, *, out=None)\n'
import torch
A = torch.tensor([[1, 2, 3], [2, 4, 5], [3, 5, 6]], dtype=torch.float32)
(eigenvalues, eigenvectors) = torch.linalg.eigh(A, UPLO='U')
print(eigenvalues)
print(eigenvectors)
eigenvalues = torch.linalg.eigvalsh(A, UPLO='U')
print(eigenvalues)