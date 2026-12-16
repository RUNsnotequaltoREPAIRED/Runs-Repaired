"""
Task 1: import PyTorch
Task 2: Generate input data
Task 3: Call the API torch.optim.SparseAdam
torch.optim.SparseAdam(params, lr=0.001, betas=(0.9, 0.999), eps=1e-08)
"""
import torch
input_data = torch.randn(1, 1, 3, 3)
torch.optim.SparseAdam([input_data], lr=0.001, betas=(0.9, 0.999), eps=1e-08)