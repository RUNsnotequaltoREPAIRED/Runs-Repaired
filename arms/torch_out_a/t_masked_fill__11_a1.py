'''
Task 1: import PyTorch
Task 2: Generate input data
Task 3: Call the API torch.Tensor.masked_fill_
torch.Tensor.masked_fill_(_input_tensor, mask, value
'''
import torch
input_tensor = torch.randn(4, 4)
print('Input Tensor: \n', input_tensor)
mask = torch.tensor([[0, 0, 1, 0], [0, 0, 0, 0], [1, 1, 1, 1], [0, 0, 0, 0]], dtype=torch.bool)
print('Mask: \n', mask)
value = (- 1)
output_tensor = input_tensor.masked_fill_(mask, value)
print('Output Tensor: \n', output_tensor)