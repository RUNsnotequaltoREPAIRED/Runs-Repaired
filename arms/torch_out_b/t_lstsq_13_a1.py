"""
Task 1: import PyTorch
Task 2: Generate input data
Task 3: Call the API torch.lstsq
torch.lstsq(input, A, *, out=None)
"""
import torch
input = torch.tensor([[1.0, 1.0, 1.0], [1.0, 2.0, 3.0], [1.0, 3.0, 6.0]], dtype=torch.float64)
A = torch.tensor([[1.0, 2.0, 3.0, 4.0], [2.0, 4.0, 6.0, 8.0], [3.0, 6.0, 9.0, 12.0]], dtype=torch.float64)
output = torch.linalg.lstsq(A, input).solution
print(output)
'\nTask 4: Call the API torch.svd\ntorch.svd(input, *, some=True, compute_uv=True, out=None)\n'
import torch
input = torch.tensor([[1.0, 1.0, 1.0], [1.0, 2.0, 3.0], [1.0, 3.0, 6.0]], dtype=torch.float64)
output = torch.svd(input)
print(output)