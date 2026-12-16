import torch
A = torch.rand(3, 3)
A = A.mm(A.t())
print(A)
L = torch.linalg.cholesky(A)
print(L)
print(L.mm(L.t()))