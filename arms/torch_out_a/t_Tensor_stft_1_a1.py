import torch

input_data = torch.randn(1, 10)
input_data.stft(n_fft=5, return_complex=True)