# Task 1: import PyTorch
# Task 2: Generate input data
# Task 3: Call the API torch.linalg.lstsq
# torch.linalg.lstsq(A, B, *, rcond=None, driver=None)
import torch
A = torch.randn(2, 3)
b = torch.randn(2)
x = torch.linalg.lstsq(A, b).solution
print(x)