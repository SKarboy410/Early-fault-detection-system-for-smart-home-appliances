from pathlib import Path
import numpy as np
import torch
import torch.nn as nn

from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    precision_score,
    recall_score,
    f1_score
)

# DEVICE AND PATHS
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "models"


# LOAD TEST DATA AND SAVED THRESHOLD
X_test = np.load(DATA_DIR / "X_test_scaled.npy")
y_test = np.load(DATA_DIR / "y_test.npy")

threshold = float(np.load(MODEL_DIR / "threshold_tuned_candidate.npy"))

# DEFINE THE SAME AUTOENCODER ARCHITECTURE
class FaultDetection(nn.Module):

    def __init__(self):
        super().__init__()

        self.encoder = nn.Sequential(
            nn.Linear(92, 46),
            nn.ReLU(),
            nn.Linear(46, 16),
            nn.ReLU()
        )

        self.decoder = nn.Sequential(
            nn.Linear(16, 46),
            nn.ReLU(),
            nn.Linear(46, 92)
        )

    def forward(self, x):
        encoded = self.encoder(x)
        reconstructed = self.decoder(encoded)
        return reconstructed


# LOAD TRAINED PARAMETERS
model = FaultDetection().to(device)

model.load_state_dict(
    torch.load(
        MODEL_DIR / "autoencoder.pth",
        map_location=device,
        weights_only=True
    )
)#moves the trained parameters into model for eval

model.eval()


# CALCULATE TEST RECONSTRUCTION ERRORS
X_test_tensor = torch.tensor(
    X_test,
    dtype=torch.float32,
    device=device
)

with torch.no_grad():
    reconstructed = model(X_test_tensor)

    test_errors = (
        (X_test_tensor - reconstructed) ** 2
    ).mean(dim=1)

test_errors = test_errors.cpu().numpy()


# Find the normal test observation with the largest error.
normal_indices = np.where(y_test == 0)[0]

worst_idx = normal_indices[
    np.argmax(test_errors[normal_indices])
]

# Calculate each feature's contribution to this observation's error.
feature_errors = (
    (X_test_tensor[worst_idx] - reconstructed[worst_idx]) ** 2
).cpu().numpy()

top_indices = np.argsort(feature_errors)[::-1][:10]

print("\n--- Worst Normal Observation ---")
print("Test row index:", int(worst_idx))
print("Overall reconstruction error:", float(test_errors[worst_idx]))

print("\nTop 10 Features by Squared Reconstruction Error:")
print("Feature index | Input (scaled) | Reconstructed (scaled) | Squared error")

for idx in top_indices:
    original_value = X_test_tensor[worst_idx, idx].item()
    reconstructed_value = reconstructed[worst_idx, idx].item()

    print(
        f"{idx:13d} | "
        f"{original_value:14.4f} | "
        f"{reconstructed_value:22.4f} | "
        f"{feature_errors[idx]:13.4f}"
    )


normal_errors = test_errors[y_test == 0]
malfunction_errors = test_errors[y_test == 1]

print("\n--- Reconstruction Error Analysis ---")

print("\nNormal observations:")
print("Mean error:", normal_errors.mean())
print("Median error:", np.median(normal_errors))
print("Maximum error:", normal_errors.max())

print("\nMalfunction observations:")
print("Mean error:", malfunction_errors.mean())
print("Median error:", np.median(malfunction_errors))
print("Minimum error:", malfunction_errors.min())
print("Maximum error:", malfunction_errors.max())


# GENERATE PREDICTIONS
y_pred = (test_errors > threshold).astype(int) #bool to int


# EVALUATE RESULTS
print("Test observations:", len(X_test))
print("True normal observations:", int((y_test == 0).sum()))
print("True malfunction observations:", int((y_test == 1).sum()))
print("Threshold:", threshold)

print("\nConfusion matrix:")
print(confusion_matrix(y_test, y_pred, labels=[0, 1]))

print("\nClassification report:")
print(
    classification_report(
        y_test,
        y_pred,
        labels=[0, 1],
        target_names=["Normal", "Malfunction"],
        zero_division=0
    )
)

print("Malfunction precision:", precision_score(
    y_test, y_pred, pos_label=1, zero_division=0
))

print("Malfunction recall:", recall_score(
    y_test, y_pred, pos_label=1, zero_division=0
))

print("Malfunction F1-score:", f1_score(
    y_test, y_pred, pos_label=1, zero_division=0
))