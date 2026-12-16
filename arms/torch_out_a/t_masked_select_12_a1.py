import torch
input_tensor = torch.randn(3, 4)
mask = torch.BoolTensor([[0, 0, 1, 0], [1, 0, 1, 0], [0, 1, 1, 0]])
output_tensor = torch.Tensor.masked_select(input_tensor, mask)
print('input_tensor:', input_tensor)
print('mask:', mask)
print('output_tensor:', output_tensor)