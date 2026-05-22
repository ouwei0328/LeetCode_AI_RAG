import torch
import torch.nn as nn
import torch.optim as optim

model = nn.Linear(10, 2)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters())

x = torch.randn(64, 10)
y = torch.randn(64, 2)

for epoch in range(10):
    output = model(x)

    loss = criterion(output, y)

    loss.backward()

    optimizer.step()

    print(loss.item())


print('git test')
