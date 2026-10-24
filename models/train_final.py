from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import train_test_split

# ============================================================
# 1. PATHS AND DEVICE
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)

# ============================================================
# 2. LOAD TRAINING DATA ONLY
# ============================================================

X_train = np.load(DATA_DIR / "X_train_scaled.npy")
y_train = np.load(DATA_DIR / "y_train.npy")
feature_names = np.load(
    DATA_DIR / "feature_names.npy",
    allow_pickle=True
)

assert len(X_train) == len(y_train)
assert X_train.shape[1] == len(feature_names)
assert X_train.shape[1] == 92, (
    f"Expected 92 features, got {X_train.shape[1]}"
)

X_normal = X_train[y_train == 0].astype(np.float32)

print("\nTraining observations:", len(y_train))
print("Normal observations:", len(X_normal))
print("Malfunction observations excluded from training:",
      int((y_train == 1).sum()))
print("Input features:", X_normal.shape[1])

# ============================================================
# 3. SPLIT NORMAL DATA
# 80% MODEL TRAINING, 20% THRESHOLD CALIBRATION
# ============================================================

X_model_train, X_calibration = train_test_split(
    X_normal,
    test_size=0.20,
    random_state=42,
    shuffle=True
)

print("\nModel-training observations:", len(X_model_train))
print("Calibration observations:", len(X_calibration))

# ============================================================
# 4. DATA LOADER
# ============================================================

train_tensor = torch.tensor(
    X_model_train,
    dtype=torch.float32
)

train_dataset = TensorDataset(train_tensor, train_tensor)

train_loader = DataLoader(
    train_dataset,
    batch_size=32,
    shuffle=True
)

# ============================================================
# 5. AUTOENCODER ARCHITECTURE
# ============================================================

class FaultDetection(nn.Module):

    def __init__(self, input_dim=92):
        super().__init__()

        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 46),
            nn.ReLU(),
            nn.Linear(46, 16),
            nn.ReLU()
        )

        self.decoder = nn.Sequential(
            nn.Linear(16, 46),
            nn.ReLU(),
            nn.Linear(46, input_dim)
        )

    def forward(self, x):
        encoded = self.encoder(x)
        reconstructed = self.decoder(encoded)
        return reconstructed


# ============================================================
# 6. INITIALIZE MODEL
# ============================================================

torch.manual_seed(42)
np.random.seed(42)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(42)

model = FaultDetection(
    input_dim=X_model_train.shape[1]
).to(device)

criterion = nn.MSELoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001
)

print("\nModel architecture:")
print(model)

# ============================================================
# 7. TRAIN ON NORMAL OBSERVATIONS ONLY
# ============================================================

num_epochs = 50

for epoch in range(num_epochs):

    model.train()
    total_loss = 0.0

    for batch_inputs, batch_targets in train_loader:

        batch_inputs = batch_inputs.to(device)
        batch_targets = batch_targets.to(device)

        optimizer.zero_grad()

        reconstructed = model(batch_inputs)
        loss = criterion(reconstructed, batch_targets)

        loss.backward()
        optimizer.step()

        total_loss += loss.item() * batch_inputs.size(0)

    mean_loss = total_loss / len(train_dataset)

    if epoch == 0 or (epoch + 1) % 5 == 0:
        print(
            f"Epoch [{epoch + 1:02d}/{num_epochs}] "
            f"Training MSE: {mean_loss:.6f}"
        )

# ============================================================
# 8. CALIBRATE P95 THRESHOLD
# ============================================================

model.eval()

calibration_tensor = torch.tensor(
    X_calibration,
    dtype=torch.float32,
    device=device
)

with torch.no_grad():

    calibration_reconstructed = model(calibration_tensor)

    calibration_errors = (
        (calibration_tensor - calibration_reconstructed) ** 2
    ).mean(dim=1).cpu().numpy()

threshold_percentile = 95

threshold = float(
    np.percentile(calibration_errors, threshold_percentile)
)

print("\n--- Threshold Calibration ---")
print("Calibration observations:", len(calibration_errors))
print("Mean reconstruction error:", calibration_errors.mean())
print("Median reconstruction error:", np.median(calibration_errors))
print("Maximum reconstruction error:", calibration_errors.max())
print(f"P{threshold_percentile} threshold:", threshold)

# ============================================================
# 9. SAVE CANDIDATE ARTIFACTS
# DO NOT OVERWRITE THE BASELINE MODEL OR THRESHOLD
# ============================================================

candidate_model_path = (
    MODEL_DIR / "autoencoder_final_candidate.pth"
)

candidate_threshold_path = (
    MODEL_DIR / "threshold_p95_candidate.npy"
)

metadata_path = (
    MODEL_DIR / "final_candidate_metadata.npz"
)

torch.save(
    model.state_dict(),
    candidate_model_path
)

np.save(
    candidate_threshold_path,
    np.array(threshold, dtype=np.float64)
)

np.savez(
    metadata_path,
    input_dim=np.array([X_normal.shape[1]]),
    threshold_percentile=np.array([threshold_percentile]),
    random_state=np.array([42]),
    epochs=np.array([num_epochs]),
    batch_size=np.array([32]),
    learning_rate=np.array([0.001]),
    training_observations=np.array([len(X_model_train)]),
    calibration_observations=np.array([len(X_calibration)])
)

print("\nCandidate artifacts saved:")
print("Model:", candidate_model_path)
print("Threshold:", candidate_threshold_path)
print("Metadata:", metadata_path)

print("\nBaseline autoencoder.pth was not overwritten.")
print("Baseline threshold.npy was not overwritten.")
print("The held-out test set was not loaded or used.")