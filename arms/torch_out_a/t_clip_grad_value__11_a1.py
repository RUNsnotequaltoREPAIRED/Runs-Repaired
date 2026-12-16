import torch
import numpy as np

data = torch.randn(1, 1, 3, 3, requires_grad=True)
print(data)

loss = data.sum()
loss.backward()

torch.nn.utils.clip_grad_value_([data], 0.5)

print(data)
print(data.grad)