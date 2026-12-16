"""
Task 1: import PyTorch
Task 2: Generate input data
Task 3: Call the API torch.nn.utils.clip_grad_value_
torch.nn.utils.clip_grad_value_(parameters, clip_value)
"""
import torch
x = torch.ones(2, 2, requires_grad=True)
y = x.sum()
y.backward()
torch.nn.utils.clip_grad_value_([x], 0.5)
print(x.grad)