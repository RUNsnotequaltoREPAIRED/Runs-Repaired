'''
Task 1: import PyTorch
Task 2: Generate input data
Task 3: Call the API torch.Tensor.masked_scatter_
torch.Tensor.masked_scatter_(input_tensor, mask, source
'''
import torch
input_tensor = torch.tensor([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
mask = torch.tensor([[0, 0, 1], [0, 1, 0], [1, 0, 0]], dtype=torch.bool)
source = torch.tensor([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
output_tensor = torch.Tensor.masked_scatter_(input_tensor, mask, source)
print('Input Tensor:')
print(input_tensor)
print('Mask:')
print(mask)
print('Source:')
print(source)
print('Output Tensor:')
print(output_tensor)