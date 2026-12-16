"""
Task 1: import PyTorch
Task 2: Generate input data
Task 3: Call the API torch.Tensor.eig
torch.Tensor.eig(_input_tensor, eigenvectors=False)
"""
import torch
_input_tensor = torch.rand(2, 2)
output_tensor = torch.linalg.eigvals(_input_tensor)
print('Input: {}'.format(_input_tensor))
print('Output: {}'.format(output_tensor))