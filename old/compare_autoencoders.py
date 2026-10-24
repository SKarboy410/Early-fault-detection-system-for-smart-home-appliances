
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import train_test_split


# DEVICE
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# PATHS
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"


# LOAD EXISTING ARRAYS
X_train = np.load(DATA_DIR / "X_train_scaled.npy")
X_test = np.load(DATA_DIR / "X_test_scaled.npy")
y_train = np.load(DATA_DIR / "y_train.npy")
y_test = np.load(DATA_DIR / "y_test.npy")

print("Loaded training data:", X_train.shape)
print("Loaded test data:", X_test.shape)

feature_names_path = DATA_DIR / "feature_names.npy"

feature_names = np.load(
    feature_names_path,
    allow_pickle=True
)

print("Number of feature names:", len(feature_names))
print("First five features:", feature_names[:5])


# Confirm feature names match the saved array dimensions
assert len(feature_names) == X_train.shape[1]
assert X_test.shape[1] == X_train.shape[1]

# Four confirmed duplicate columns to remove
duplicate_names = [
    "ActP__absolute_maximum",
    "Current__absolute_maximum",
    "Vibration__absolute_maximum",
    "ActP__absolute_maximum.1",
]

# Find their column positions by name
duplicate_indices = [
    int(np.where(feature_names == name)[0][0])
    for name in duplicate_names
]

# Keep all other columns
keep_indices = [
    i for i in range(len(feature_names))
    if i not in duplicate_indices
]

# Create deduplicated copies
X_train_dedup = X_train[:, keep_indices]
X_test_dedup = X_test[:, keep_indices]
feature_names_dedup = feature_names[keep_indices]

print("Removed columns:", duplicate_names)
print("Training shape after removal:", X_train_dedup.shape)
print("Test shape after removal:", X_test_dedup.shape)
print("Remaining feature count:", len(feature_names_dedup))



# SELECT NORMAL TRAINING OBSERVATIONS
normal_mask = (y_train == 0)
X_normal_92 = X_train[normal_mask]
X_normal_88 = X_train_dedup[normal_mask]

# SAME TRAIN / VALIDATION SPLIT FOR BOTH MODELS
indices = np.arange(len(X_normal_92))

train_idx, val_idx = train_test_split(
    indices,
    test_size=0.20,
    random_state=42
)

X_train_92 = X_normal_92[train_idx]
X_val_92 = X_normal_92[val_idx]

X_train_88 = X_normal_88[train_idx]
X_val_88 = X_normal_88[val_idx]

print("92-feature training:", X_train_92.shape)
print("92-feature validation:", X_val_92.shape)
print("88-feature training:", X_train_88.shape)
print("88-feature validation:", X_val_88.shape)


# FLEXIBLE AUTOENCODER
class FaultDetection(nn.Module):
    def __init__(self, input_dim):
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
        return self.decoder(self.encoder(x))


def train_autoencoder(X_train_part, X_val_part, seed=42):
    torch.manual_seed(seed)

    train_tensor = torch.tensor(
        X_train_part, dtype=torch.float32
    )
    val_tensor = torch.tensor(
        X_val_part, dtype=torch.float32
    )

    train_loader = DataLoader(
        TensorDataset(train_tensor, train_tensor),
        batch_size=32,
        shuffle=True
    )

    model = FaultDetection(
        input_dim=X_train_part.shape[1]
    ).to(device)

    optimizer = torch.optim.Adam(
        model.parameters(), lr=0.001
    )
    criterion = nn.MSELoss()

    for epoch in range(50):
        model.train()
        total_loss = 0.0

        for xb, target in train_loader:
            xb = xb.to(device)
            target = target.to(device)

            optimizer.zero_grad()
            reconstructed = model(xb)
            loss = criterion(reconstructed, target)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * xb.size(0)

        model.eval()
        val_total = 0.0

        with torch.no_grad():
            for start in range(0, len(val_tensor), 32):
                xb = val_tensor[start:start + 32].to(device)
                reconstructed = model(xb)
                loss = criterion(reconstructed, xb)
                val_total += loss.item() * len(xb)

        if epoch == 49:
            print(
                f"{X_train_part.shape[1]} features | "
                f"Train MSE: {total_loss / len(train_tensor):.4f} | "
                f"Validation MSE: {val_total / len(val_tensor):.4f}"
            )

    model.eval()
    with torch.no_grad():
        val_device = val_tensor.to(device)
        reconstructed = model(val_device)
        errors = (
            (val_device - reconstructed) ** 2
        ).mean(dim=1).cpu().numpy()

    threshold = np.percentile(errors, 95)

    return model, errors, threshold


# TRAIN BOTH EXPERIMENTS
model_92, errors_92, threshold_92 = train_autoencoder(
    X_train_92, X_val_92
)

model_88, errors_88, threshold_88 = train_autoencoder(
    X_train_88, X_val_88
)

print("\nCOMPARISON")
print("92-feature threshold:", threshold_92)
print("88-feature threshold:", threshold_88)
print("92-feature mean validation MSE:", errors_92.mean())
print("88-feature mean validation MSE:", errors_88.mean())


from sklearn.metrics import confusion_matrix, classification_report


def evaluate_model(model, X_test_part, y_test, threshold, name):
    model.eval()

    test_tensor = torch.tensor(
        X_test_part, dtype=torch.float32, device=device
    )

    with torch.no_grad():
        reconstructed = model(test_tensor)
        errors = (
            (test_tensor - reconstructed) ** 2
        ).mean(dim=1).cpu().numpy()

    predictions = (errors > threshold).astype(int)
    actual = np.asarray(y_test, dtype=int)

    print(f"\n{'=' * 15} {name} {'=' * 15}")
    print("Confusion matrix:")
    print(confusion_matrix(actual, predictions, labels=[0, 1]))

    print("\nClassification report:")
    print(
        classification_report(
            actual,
            predictions,
            labels=[0, 1],
            target_names=["Normal", "Malfunction"],
            zero_division=0
        )
    )


evaluate_model(
    model_92, X_test, y_test, threshold_92,
    "BASELINE: 92 FEATURES"
)

evaluate_model(
    model_88, X_test_dedup, y_test, threshold_88,
    "DEDUPLICATED: 88 FEATURES"
)

