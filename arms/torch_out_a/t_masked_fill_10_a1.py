'''
Task 1: import PyTorch
Task 2: Generate input data
Task 3: Call the API torch.Tensor.masked_fill
torch.Tensor.masked_fill(_input_tensor, mask, value)
'''
'''
Task 1: import PyTorch
'''
import torch
'''
Task 2: Generate input data
'''
input_tensor = torch.arange(0, 12).view(3, 4)
mask = torch.tensor([[1, 1, 0, 0], [0, 0, 1, 1], [1, 1, 1, 1]], dtype=torch.uint8).bool()
'''
Task 3: Call the API torch.Tensor.masked_fill
torch.Tensor.masked_fill(_input_tensor, mask, value)
'''
output_tensor = input_tensor.masked_fill(mask, (- 1))
print('input_tensor:', input_tensor)
print('mask:', mask)
print('output_tensor:', output_tensor)