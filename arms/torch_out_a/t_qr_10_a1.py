import torch
input_data = torch.Tensor([[1, 2, 3], [4, 5, 6]])
(q, r) = torch.linalg.qr(input_data, mode='reduced')
print('Q: ', q)
print('R: ', r)