import torch
_input_tensor = torch.rand(3, 3)
A = torch.rand(3, 3)
torch.linalg.lstsq(A, _input_tensor)