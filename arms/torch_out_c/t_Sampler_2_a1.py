"""
Task 1: import PyTorch
Task 2: Generate input data
Task 3: Call the API torch.utils.data.Sampler
torch.utils.data.Sampler(data_source)
"""
import torch
import torch.utils.data
import torch
x = torch.randn(10, 3)
y = torch.randint(0, 2, (10,))
torch.utils.data.Sampler()