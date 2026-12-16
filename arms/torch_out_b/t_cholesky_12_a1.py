"""
Task 1: import PyTorch
Task 2: Generate input data
Task 3: Call the API torch.Tensor.cholesky
torch.Tensor.cholesky(_input_tensor, upper=False)
"""
import torch
input_tensor = torch.Tensor([[4, 12, -16], [12, 37, -43], [-16, -43, 98]])
output_tensor = torch.linalg.cholesky(input_tensor)
print(output_tensor)