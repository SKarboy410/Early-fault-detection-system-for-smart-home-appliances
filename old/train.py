from pathlib import Path
import numpy as np
import torch

from torch.utils.data import TensorDataset
from torch.utils.data import DataLoader
import torch.nn as nn

from sklearn.model_selection import train_test_split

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

# SELECT NORMAL CONDITIONS
normal_mask = y_train == 0;
X_train_normal = X_train[normal_mask]

#apply the same principle as train test spit to train validate split
X_normal_train, X_normal_val = train_test_split(X_train_normal, test_size=0.20, random_state=42) #only for normal case

#TENSOR CREATION
X_train_tensor = torch.tensor(X_normal_train, dtype=torch.float32)
X_val_tensor = torch.tensor(X_normal_val, dtype=torch.float32)

#AUTOENCODER INPUTS
train_dataset = TensorDataset(X_train_tensor, X_train_tensor)
val_dataset = TensorDataset(X_val_tensor, X_val_tensor)

#DATALOADERS
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=32)



print("Training observations:", len(train_dataset))
print("Validation observations:", len(val_dataset))
print("Training batches:", len(train_loader))
print("Validation batches:", len(val_loader))


#NEURAL NETWORK
class FaultDetection(nn.Module):

    def __init__(self):
        super().__init__()

        self.encoder = nn.Sequential(
            nn.Linear(92,46),
            nn.ReLU(),

            nn.Linear(46,16),
            nn.ReLU()
        )   

        self.decoder = nn.Sequential(
            nn.Linear(16,46),
            nn.ReLU(),

            nn.Linear(46,92),
        )

    def forward(self, x):
        encoded = self.encoder(x)
        reconstructed = self.decoder(encoded)
        return reconstructed


model = FaultDetection().to(device)
print(model)

#TEST AUTOENCODER
X_batch, target_batch = next(iter(train_loader))

X_batch = X_batch.to(device)
target_batch = target_batch.to(device)

with torch.no_grad():
    reconstructed = model(X_batch)

print("Input shape:", X_batch.shape)
print("Reconstructed shape:", reconstructed.shape)
print("Device:", next(model.parameters()).device)

#RECONSTRUCTION LOSS
criterion = nn.MSELoss()

with torch.no_grad():
    loss = criterion(reconstructed, target_batch)

print("Reconstruction loss:", loss.item())

#OPTIMIZER 
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)


# TRAINING LOOP
num_epochs = 50

for epoch in range(num_epochs):

    # TRAINING PHASE
    model.train()
    train_total_loss = 0.0

    for X_batch, target_batch in train_loader:

        X_batch = X_batch.to(device)
        target_batch = target_batch.to(device)

        optimizer.zero_grad()

        reconstructed = model(X_batch)
        loss = criterion(reconstructed, target_batch)

        loss.backward()
        optimizer.step()

        train_total_loss += loss.item() * X_batch.size(0)

    train_loss = train_total_loss / len(train_loader.dataset)

    # VALIDATION PHASE
    model.eval()
    val_loss_total = 0.0

    with torch.no_grad():
        for X_batch, target_batch in val_loader:

            X_batch = X_batch.to(device)
            target_batch = target_batch.to(device)

            reconstructed = model(X_batch)
            loss = criterion(reconstructed, target_batch)

            val_loss_total += loss.item() * X_batch.size(0)

    val_loss = val_loss_total / len(val_loader.dataset)

    print(
        f"Epoch [{epoch + 1}/{num_epochs}] "
        f"Train Loss: {train_loss:.4f} "
        f"Validation Loss: {val_loss:.4f}"
    )



# SAVE TRAINED MODEL
MODEL_DIR = BASE_DIR / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

model_path = MODEL_DIR / "autoencoder.pth"

torch.save(model.state_dict(), model_path)

print("Model saved to:", model_path)

# CALCULATE NORMAL VALIDATION ERRORS

model.eval()

with torch.no_grad():
    val_features = torch.tensor(
        X_normal_val,
        dtype=torch.float32,
        device=device
    )

    val_reconstructed = model(val_features)

    # One MSE value per observation
    val_errors = (
        (val_features - val_reconstructed) ** 2
    ).mean(dim=1)

val_errors = val_errors.cpu().numpy()

print("Number of validation errors:", len(val_errors))
print("Mean validation error:", val_errors.mean())
print("Maximum validation error:", val_errors.max())# SELECT PROVISIONAL ANOMALY THRESHOLD

threshold = np.percentile(val_errors, 95)
print("Anomaly threshold:", threshold) #acceptable number after which anamoly is flagged

# SAVE THRESHOLD
threshold_path = MODEL_DIR / "threshold.npy"

np.save(threshold_path, threshold)
print("Threshold saved to:", threshold_path)


