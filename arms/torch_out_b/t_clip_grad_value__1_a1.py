"""
Task 1: import PyTorch
Task 2: Generate input data
Task 3: Call the API torch.nn.utils.clip_grad_value_
torch.nn.utils.clip_grad_value_(parameters, clip_value)
"""
import torch
import torch.nn as nn
import torch
import torch.nn as nn
x = torch.randn(1, requires_grad=True)
y = torch.randn(1, requires_grad=True)
x.grad = torch.ones_like(x)
torch.nn.utils.clip_grad_value_([x], 0.5)
y.grad = torch.ones_like(y)
torch.nn.utils.clip_grad_value_([y], 0.5)
print(x.grad)
print(y.grad)