"""
Task 1: import PyTorch
Task 2: Generate input data
Task 3: Call the API torch.qr
torch.qr(input, some=True, *, out=None)
"""
import torch
import torch
input = torch.randn(2, 3)
print('Input data: ', input)
q, r = torch.linalg.qr(input)
print('Q: ', q)
print('R: ', r)
print('Q*R: ', q.mm(r))
print('Q.T*Q: ', q.t().mm(q))
print('Q*Q.T: ', q.mm(q.t()))