# Task 1: import PyTorch
# Task 2: Generate input data
# Task 3: Call the API torch.linalg.eig
# torch.linalg.eig(A)
import torch

input_data = torch.randn(2, 2)
print('input_data: ', input_data)
(eigen_values_complex, eigen_vectors_complex) = torch.linalg.eig(input_data)
print('eigen_values_complex: ', eigen_values_complex)
print('eigen_vectors_complex: ', eigen_vectors_complex)
eigen_values_complex = torch.linalg.eigvals(input_data)
print('eigen_values_complex: ', eigen_values_complex)

# Task 1: import PyTorch
# Task 2: Generate input data
# Task 3: Call the API torch.einsum
# torch.einsum(equation, *operands)
import torch

input_data = torch.randn(2, 3, 4)
print('input_data: ', input_data)
output = torch.einsum('ijk->ik', input_data)
print('output: ', output)