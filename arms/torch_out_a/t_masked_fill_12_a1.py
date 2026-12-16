import torch
input_tensor = torch.rand(3, 3)
mask = torch.tensor([[0, 0, 1], [0, 1, 0], [1, 0, 0]]).bool()
value = (- 1)
output_tensor = input_tensor.masked_fill(mask, value)
print(output_tensor)