"""
Task 1: import PyTorch
Task 2: Generate input data
Task 3: Call the API torch.Tensor.stft
torch.Tensor.stft(_input_tensor, n_fft, hop_length=None, win_length=None, window=None, center=True, pad_mode='reflect', normalized=False, onesided=None, return_complex=None)
"""
import torch
import torch
input_data = torch.randn(1, 10)
input_data.stft(n_fft=5, return_complex=False)