import torch
print('Task 1: import PyTorch')
print('Task 2: Generate input data')
input_data = torch.randn(3, 5)
print('Input data: ', input_data)
print('Task 3: Call the API torch.linalg.qr')
(q, r) = torch.linalg.qr(input_data, mode='reduced')
print('Q: ', q)
print('R: ', r)