import torch
import torch.nn as nn

def build_fixed_model(input_dim=20, num_classes=10):
    # Standard fully connected network.
    # Avoids nn.MultiheadAttention and key_padding_mask completely,
    # so the "only bool and floating types of key_padding_mask are
    # supported" assertion can never be triggered.
    model = nn.Sequential(
        nn.Linear(input_dim, 128),
        nn.ReLU(),
        nn.Linear(128, 64),
        nn.ReLU(),
        nn.Linear(64, num_classes),
    )
    return model
build_fixed_model()
