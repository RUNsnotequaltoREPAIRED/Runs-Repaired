# Task 1: import PyTorch
# Task 2: Generate input data
# Task 3: Call the API torch.nn.utils.clip_grad_value_
# torch.nn.utils.clip_grad_value_(parameters, clip_value)
import torch
from torch.nn.utils import clip_grad_value_

torch.manual_seed(0)
input_data = torch.randn(100, 100, requires_grad=True)
clip_value = 0.5

# Populate the gradient so clip_grad_value_ has non-empty grads to operate on
loss = (input_data ** 2).sum()
loss.backward()

# Clip the gradients of the tensor in-place
clip_grad_value_([input_data], clip_value)

print(input_data)