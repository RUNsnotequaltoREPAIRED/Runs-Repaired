"""
Task 1: import PyTorch
Task 2: Generate input data
Task 3: Call the API torch.Tensor.lstsq
torch.Tensor.lstsq(_input_tensor, A)
"""
import torch
_input_tensor = torch.rand(3, 3)
A = torch.rand(3, 3)
torch.linalg.lstsq(A, _input_tensor).solution