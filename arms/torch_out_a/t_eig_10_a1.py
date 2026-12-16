import torch
input = torch.randn(3, 3)
print(input)
(eigenvalues_complex, eigenvectors_complex) = torch.linalg.eig(input)
print(eigenvalues_complex)
print(eigenvectors_complex)
eigenvalues_complex = torch.linalg.eigvals(input)
print(eigenvalues_complex)