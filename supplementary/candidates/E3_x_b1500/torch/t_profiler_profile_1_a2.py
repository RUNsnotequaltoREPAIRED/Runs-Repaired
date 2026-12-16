import torch

x = torch.rand(1000, 1000)
y = torch.rand(1000, 1000)

activities = [torch.profiler.ProfilerActivity.CPU]
if torch.cuda.is_available():
    activities.append(torch.profiler.ProfilerActivity.CUDA)

with torch.profiler.profile(activities=activities, record_shapes=True, with_stack=True, with_flops=True, with_modules=True):
    z = (x + y)

with torch.profiler.profile(activities=activities, record_shapes=True, with_stack=True, with_flops=True, with_modules=True):
    z = (x + y)