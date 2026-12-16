import torch
input_data = torch.Tensor([[4, 12, (- 16)], [12, 37, (- 43)], [(- 16), (- 43), 98]])
torch.linalg.cholesky(input_data)