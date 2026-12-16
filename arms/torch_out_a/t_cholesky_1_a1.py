import torch
input = torch.Tensor([[4, 12, (- 16)], [12, 37, (- 43)], [(- 16), (- 43), 98]])
print(input)
output = torch.linalg.cholesky(input)
print(output)