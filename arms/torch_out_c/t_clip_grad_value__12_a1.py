"""
Task 1: import PyTorch
Task 2: Generate input data
Task 3: Call the API torch.nn.utils.clip_grad_value_
torch.nn.utils.clip_grad_value_(parameters, clip_value)
"""
import torch
from torch.nn.utils import clip_grad_value_
input_data = torch.randn(100, 100)
clip_value = 0.5
input_data.grad = torch.ones_like(input_data)
clip_grad_value_([input_data], clip_value)
print(input_data)