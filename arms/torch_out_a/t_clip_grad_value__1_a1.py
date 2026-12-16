import torch
import torch.nn as nn

x = torch.randn(1, requires_grad=True)
y = torch.randn(1, requires_grad=True)
z = x * 2 + y * 3
z.backward()
torch.nn.utils.clip_grad_value_([x], 0.5)
torch.nn.utils.clip_grad_value_([y], 0.5)
print(x.grad)
print(y.grad)