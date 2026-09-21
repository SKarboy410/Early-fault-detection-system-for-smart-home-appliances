from pathlib import Path
import numpy as np
import torch

from torch.utils.data import TensorDataset
from torch.utils.data import DataLoader
import torch.nn as nn

#INITIALIZE DEVICE
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

#IMPORT SCALED DATA
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"

X_train = np.load(DATA_DIR / "X_train_scaled.npy")
X_test = np.load(DATA_DIR / "X_test_scaled.npy")
y_train = np.load(DATA_DIR / "y_train.npy")
y_test = np.load(DATA_DIR / "y_test.npy")

#DATA CONDITIONING
#convert arrays to pytorch tensor
X_train_tensor = torch.tensor(X_train, dtype=torch.float32)
X_test_tensor = torch.tensor(X_test, dtype=torch.float32)

y_train_tensor = torch.tensor(y_train, dtype=torch.float32)
y_test_tensor = torch.tensor(y_test, dtype=torch.float32)

#create pytorch dataset
train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
test_dataset = TensorDataset(X_test_tensor, y_test_tensor)

#create dataloader
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)


#NEURAL NETWORK
class FaultDetectionNetwork(nn.Module):

    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(92, 32),
            nn.ReLU(),

            nn.Linear(32, 16),
            nn.ReLU(),

            nn.Linear(16, 1),
        )

    def forward(self, x):
        return self.network(x)


model = FaultDetectionNetwork().to(device)
print(model)

# Calculate class weight for the minority class
pos_weight = len(y_train[y_train==0])/len(y_train[y_train==1])
print("Positive class weight:", pos_weight)

# Convert class weight to a PyTorch tensor
pos_weight = torch.tensor([pos_weight], dtype = torch.float32, device = device)

#loss
criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

#optimization
learning_rate = 0.001
optimizer = torch.optim.Adam(model.parameters(), lr = learning_rate)

#TRAINING

X_batch, y_batch = next(iter(train_loader))

X_batch = X_batch.to(device)
y_batch = y_batch.to(device)

#reset previously stored gradients
optimizer.zero_grad()

#forward pass
outputs = model(X_batch)

#match target shape to model shape
y_batch = y_batch.unsqueeze(1)

#calculate loss
loss = criterion(outputs, y_batch)

#back pass
loss.backward()

#update model parameters
optimizer.step()

print("Batch Loss:",loss.item())



