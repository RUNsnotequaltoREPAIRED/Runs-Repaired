"""
Task 1: import PyTorch
Task 2: Generate input data
Task 3: Call the API torch.utils.data.Sampler
torch.utils.data.Sampler(data_source)
"""
import torch
import numpy as np
import torch
data = np.array([[1, 2], [3, 4], [5, 6], [7, 8], [9, 10], [11, 12], [13, 14], [15, 16], [17, 18], [19, 20]])
sampler = torch.utils.data.Sampler()
print(sampler)