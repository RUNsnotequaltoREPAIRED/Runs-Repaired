# Task 1: import PyTorch
# Task 2: Generate input data
# Task 3: Call the API torch.linalg.qr
import torch
A = torch.randn(3, 5)
(A_q, A_r) = torch.linalg.qr(A, mode='reduced')
print(A_q.size(), A_r.size())
A = torch.randn(3, 3)
b = torch.randn(3, 2)
x = torch.linalg.solve_triangular(A, b, upper=True)
print(x.size())