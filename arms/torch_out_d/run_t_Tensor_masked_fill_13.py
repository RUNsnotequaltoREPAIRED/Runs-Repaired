import torch
import torch.nn as nn


class FixedNet(nn.Module):
    def __init__(self, input_dim=20, num_classes=10):
        super(FixedNet, self).__init__()
        self.fc1 = nn.Linear(input_dim, 128)
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, num_classes)
        self.relu = nn.ReLU()

    def forward(self, x, mask=None):
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))

        if mask is not None:
            # Fixed: masked_fill_ only supports boolean masks in newer PyTorch.
            # Convert integer (int64) masks to bool before applying.
            if mask.dtype != torch.bool:
                mask = mask.bool()
            x = x.masked_fill(mask, 0.0)

        x = self.fc3(x)
        return x


def build_fixed_model(input_dim=20, num_classes=10):
    model = FixedNet(input_dim, num_classes)
    return model
build_fixed_model()
