"""
Task 1: import PyTorch
Task 2: Generate input data
Task 3: Call the API torch.nn.utils.clip_grad_value_
torch.nn.utils.clip_grad_value_(parameters, clip_value)
"""
import torch
import numpy as np
import torch
import numpy as np
data = torch.randn(1, 1, 3, 3)
print(data)
data.grad = torch.ones_like(data)
torch.nn.utils.clip_grad_value_([data], 0.5)
print(data)