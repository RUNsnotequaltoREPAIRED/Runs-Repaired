import torch
input_tensor = torch.Tensor([[4, 12, (- 16)], [12, 37, (- 43)], [(- 16), (- 43), 98]])
output_tensor = torch.linalg.cholesky(input_tensor)
print(output_tensor)