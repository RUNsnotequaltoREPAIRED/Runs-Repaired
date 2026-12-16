# Task 1: import PyTorch
# Task 2: Generate input data
# Task 3: Call the API torch.optim.lr_scheduler.ReduceLROnPlateau
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.optim.lr_scheduler import ReduceLROnPlateau

x = torch.randn(100, 1)
y = ((2 * x) + 3) + torch.randn(100, 1)

model = nn.Linear(1, 1)
optimizer = optim.SGD(model.parameters(), lr=0.001)
scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.1, patience=10,
                              threshold=0.0001, threshold_mode='rel',
                              cooldown=0, min_lr=0, eps=1e-08)

criterion = nn.MSELoss()
for epoch in range(50):
    optimizer.zero_grad()
    outputs = model(x)
    loss = criterion(outputs, y)
    loss.backward()
    optimizer.step()
    scheduler.step(loss)

print("Training completed. Final loss:", loss.item())
print("Learning rate:", optimizer.param_groups[0]['lr'])