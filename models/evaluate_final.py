from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    precision_score,
    recall_score,
    f1_score,
    balanced_accuracy_score,
)

# ============================================================
# 1. PATHS AND DEVICE
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "models"

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Device:", device)

# ============================================================
# 2. LOAD TEST DATA AND MATCHING CANDIDATE ARTIFACTS
# ============================================================

X_test = np.load(DATA_DIR / "X_test_scaled.npy")
y_test = np.load(DATA_DIR / "y_test.npy")

threshold = float(
    np.load(MODEL_DIR / "threshold_p95_candidate.npy")
)

print("\nTest observations:", len(X_test))
print("Test features:", X_test.shape[1])
print("Normal test observations:", int((y_test == 0).sum()))
print("Malfunction test observations:", int((y_test == 1).sum()))

assert X_test.shape[1] == 92, (
    f"Expected 92 test features, got {X_test.shape[1]}"
)

# ============================================================
# 3. DEFINE THE SAME AUTOENCODER ARCHITECTURE
# ============================================================

class FaultDetection(nn.Module):

    def __init__(self, input_dim=92):
        super().__init__()

        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 46),
            nn.ReLU(),
            nn.Linear(46, 16),
            nn.ReLU(),
        )

        self.decoder = nn.Sequential(
            nn.Linear(16, 46),
            nn.ReLU(),
            nn.Linear(46, input_dim),
        )

    def forward(self, x):
        return self.decoder(self.encoder(x))


# ============================================================
# 4. LOAD CANDIDATE MODEL
# ============================================================

model = FaultDetection(input_dim=92).to(device)

model.load_state_dict(
    torch.load(
        MODEL_DIR / "autoencoder_final_candidate.pth",
        map_location=device,
        weights_only=True,
    )
)

model.eval()

# ============================================================
# 5. CALCULATE TEST RECONSTRUCTION ERRORS
# ============================================================

X_test_tensor = torch.tensor(
    X_test,
    dtype=torch.float32,
    device=device,
)

with torch.no_grad():
    reconstructed = model(X_test_tensor)

    test_errors = (
        (X_test_tensor - reconstructed) ** 2
    ).mean(dim=1)

test_errors = test_errors.cpu().numpy()

# ============================================================
# 6. GENERATE PREDICTIONS
# ============================================================

y_pred = (test_errors > threshold).astype(int)

# ============================================================
# 7. EVALUATE ON THE UNTOUCHED TEST SET
# ============================================================

print("\n" + "=" * 60)
print("FINAL CANDIDATE TEST RESULTS")
print("=" * 60)

print("Threshold:", threshold)

print("\nConfusion matrix:")
print(
    confusion_matrix(
        y_test,
        y_pred,
        labels=[0, 1],
    )
)

print("\nClassification report:")
print(
    classification_report(
        y_test,
        y_pred,
        labels=[0, 1],
        target_names=["Normal", "Malfunction"],
        zero_division=0,
    )
)

precision = precision_score(
    y_test, y_pred, pos_label=1, zero_division=0
)

recall = recall_score(
    y_test, y_pred, pos_label=1, zero_division=0
)

f1 = f1_score(
    y_test, y_pred, pos_label=1, zero_division=0
)

balanced_accuracy = balanced_accuracy_score(
    y_test, y_pred
)

tn, fp, fn, tp = confusion_matrix(
    y_test,
    y_pred,
    labels=[0, 1],
).ravel()

false_alarm_rate = (
    fp / (fp + tn) if (fp + tn) > 0 else 0.0
)

print("\nKey metrics:")
print(f"Malfunction precision: {precision:.4f}")
print(f"Malfunction recall: {recall:.4f}")
print(f"Malfunction F1-score: {f1:.4f}")
print(f"Balanced accuracy: {balanced_accuracy:.4f}")
print(f"False-alarm rate: {false_alarm_rate:.4f}")

print("\nConfusion matrix counts:")
print("True positives:", int(tp))
print("False positives:", int(fp))
print("False negatives:", int(fn))
print("True negatives:", int(tn))

print("\nEvaluation complete.")
print("No model training or threshold tuning was performed.")