import torch
input_tensor = torch.randn(4, 4)
mask = torch.BoolTensor([[0, 0, 0, 0], [1, 1, 1, 1], [0, 0, 0, 0], [1, 1, 1, 1]])
value = (- 1)
input_tensor.masked_fill_(mask, value)
print('Input Tensor: \n', input_tensor)