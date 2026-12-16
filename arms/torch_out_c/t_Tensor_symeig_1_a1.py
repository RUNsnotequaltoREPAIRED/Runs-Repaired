"""
Task 1: import PyTorch
Task 2: Generate input data
Task 3: Call the API torch.Tensor.symeig
torch.Tensor.symeig(_input_tensor, eigenvectors=False, upper=True)
"""
import torch
from torch.autograd import Variable
input_tensor = Variable(torch.randn(2, 2))
symeig_output = torch.Tensor.symeig(input_tensor, eigenvectors=True)
print('input_tensor is: \n', input_tensor)
print('symeig_output is: \n', symeig_output)