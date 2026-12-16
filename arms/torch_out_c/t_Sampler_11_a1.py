"""
Task 1: import PyTorch
Task 2: Generate input data
Task 3: Call the API torch.utils.data.Sampler
torch.utils.data.Sampler(data_source)
"""
import torch
import torch.utils.data
input_data = torch.randn(10)
sampler = torch.utils.data.Sampler()
print('input_data: ', input_data)
print('sampler: ', sampler)