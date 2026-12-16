import torch
input = torch.randn(3, 3)
input = (input + input.t())
print('Input data: ', input)
(eigenvalues, eigenvectors) = torch.linalg.eigh(input, UPLO='U')
print('Eigenvalues: ', eigenvalues)
print('Eigenvectors: ', eigenvectors)