# Task 1: import PyTorch
# Task 2: Generate input data
# Task 3: Call the API torch.linalg.eigh (replacement for removed torch.Tensor.symeig)
import torch

input_tensor = torch.randn(2, 2)
symeig_output = torch.linalg.eigh(input_tensor, UPLO='U')
print('input_tensor is: \n', input_tensor)
print('symeig_output is: \n', symeig_output)