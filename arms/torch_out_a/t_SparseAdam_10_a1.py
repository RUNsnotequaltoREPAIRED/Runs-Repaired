'''
Task 1: import PyTorch
Task 2: Generate input data
Task 3: Call the API torch.optim.SparseAdam
torch.optim.SparseAdam(params, lr=0.001, betas=(0.9, 0.999), eps=1e-08)
'''
import torch
(n, m) = (10, 20)
x = torch.randn(n, m)
x.requires_grad_(True)
y = torch.randn(n, m)
torch.optim.SparseAdam([x], lr=0.001, betas=(0.9, 0.999), eps=1e-08)