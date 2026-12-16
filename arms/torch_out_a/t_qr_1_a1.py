import torch
input = torch.randn(2, 3)
print('Input data: ', input)
(q, r) = torch.linalg.qr(input, mode='reduced')
print('Q: ', q)
print('R: ', r)
print('Q*R: ', q.mm(r))
print('Q.T*Q: ', q.t().mm(q))
print('Q*Q.T: ', q.mm(q.t()))