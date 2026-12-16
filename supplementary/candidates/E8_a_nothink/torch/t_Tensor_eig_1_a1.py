import torch
_input_tensor = torch.rand(2, 2)
output_tensor = torch.linalg.eigvals(_input_tensor)
print('Input: {}'.format(_input_tensor))
print('Output: {}'.format(output_tensor))