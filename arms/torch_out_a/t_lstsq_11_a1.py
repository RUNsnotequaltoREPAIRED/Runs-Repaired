'\nTask 1: import PyTorch\nTask 2: Generate input data\nTask 3: Call the API torch.linalg.lstsq\ntorch.linalg.lstsq(A, B, *, rcond=None, driver=None)\n'
import torch
print(torch.__version__)
A = torch.rand(3, 3)
b = torch.rand(3, 1)
result = torch.linalg.lstsq(A, b)
print(result)
print(result.solution)