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


if __name__ == "__main__":
    model = build_fixed_model()

    x = torch.randn(8, 20)

    # Simulate an int64 mask, which previously triggered:
    # RuntimeError: masked_fill_ only supports boolean masks, but got mask with dtype __int64
    mask = (torch.rand(8, 64) > 0.5).long()

    out = model(x, mask)
    print(out.shape)  # torch.Size([8, 10])

Key points of the fix:
- `mask.bool()` explicitly converts an int64 (or any numeric) mask to a boolean mask before `masked_fill_` is called.
- Alternatively, a comparison such as `mask == 0` naturally produces a boolean tensor and would also work.
- The network structure itself (20 → 128 → 64 → 10 with ReLU activations) is a standard feed-forward classifier, kept unchanged apart from the mask handling.
build_fixed_model()
