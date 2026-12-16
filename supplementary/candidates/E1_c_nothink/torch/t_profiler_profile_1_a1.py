import torch
from torch.profiler import ProfilerActivity
import torch
x = torch.rand(1000, 1000)
y = torch.rand(1000, 1000)
torch.profiler.profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=True, with_stack=True, with_flops=True, with_modules=True)
z = (x + y)
torch.profiler.profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=True, with_stack=True, with_flops=True, with_modules=True)
z = (x + y)