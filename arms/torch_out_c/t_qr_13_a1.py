"""
Task 1: import PyTorch
Task 2: Generate input data
Task 3: Call the API torch.qr
torch.qr(input, some=True, *, out=None)
"""
import torch
A = torch.randn(3, 5)
A_q, A_r = torch.linalg.qr(A)
print(A_q.size(), A_r.size())
A = torch.randn(3, 3)
b = torch.randn(3, 2)
x = torch.triangular_solve(b, A)[0]
print(x.size())