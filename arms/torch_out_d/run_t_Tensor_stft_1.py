import torch
import torch.nn as nn

def build_fixed_model(input_dim=20, num_classes=10):
    model = nn.Sequential(
        nn.Linear(input_dim, 128),
        nn.ReLU(),
        nn.Dropout(0.2),
        nn.Linear(128, 64),
        nn.ReLU(),
        nn.Dropout(0.2),
        nn.Linear(64, num_classes),
    )
    return model
build_fixed_model()
