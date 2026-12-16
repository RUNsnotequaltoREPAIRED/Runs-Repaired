import torch
if True:
    input = torch.randn(3, 3)
    print('Input data: ', input)
    output = torch.linalg.matrix_rank(input)
    print('Output: ', output)