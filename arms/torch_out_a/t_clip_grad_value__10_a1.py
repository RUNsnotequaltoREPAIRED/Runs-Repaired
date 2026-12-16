import torch
import torch.nn as nn
import torch.optim as optim

x = torch.randn(1, requires_grad=True)
y = torch.randn(1, requires_grad=True)
loss = x * 2 + y * 3
loss.backward(torch.ones_like(loss))
torch.nn.utils.clip_grad_value_(x, 1)
torch.nn.utils.clip_grad_value_(y, 1)
print(x.grad)
print(y.grad)

a = torch.randn(1, requires_grad=True)
b = torch.randn(1, requires_grad=True)
loss2 = a * b
loss2.backward()
torch.nn.utils.clip_grad_norm_([a, b], 1, norm_type=2)
print(a.grad)
print(b.grad)