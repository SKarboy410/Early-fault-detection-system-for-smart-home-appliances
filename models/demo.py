
import numpy as np
import torch
import torch.nn as nn
from pathlib import Path

# --------------------------------------------------
# 1. File paths
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "autoencoder_final_candidate.pth"
THRESHOLD_PATH = BASE_DIR / "threshold_p95_candidate.npy"
FEATURES_PATH = BASE_DIR.parent / "data" / "feature_names.npy"
X_TEST_PATH = BASE_DIR.parent / "data" / "X_test_scaled.npy"
Y_TEST_PATH = BASE_DIR.parent / "data" / "y_test.npy"

# If demo.py is inside the project root instead of models/,
# use the alternative paths below when necessary.
if not MODEL_PATH.exists():
    MODEL_PATH = BASE_DIR / "models" / "autoencoder_final_candidate.pth"
    THRESHOLD_PATH = BASE_DIR / "models" / "threshold_p95_candidate.npy"

if not FEATURES_PATH.exists():
    FEATURES_PATH = BASE_DIR / "data" / "feature_names.npy"
    X_TEST_PATH = BASE_DIR / "data" / "X_test_scaled.npy"
    Y_TEST_PATH = BASE_DIR / "data" / "y_test.npy"


# --------------------------------------------------
# 2. Define the autoencoder
# --------------------------------------------------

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
        return self.decoder(self.encoder(x))


# --------------------------------------------------
# 3. Load model and supporting files
# --------------------------------------------------

device = torch.device("cpu")

model = FaultDetection(input_dim=92).to(device)
model.load_state_dict(
    torch.load(MODEL_PATH, map_location=device, weights_only=True)
)
model.eval()

threshold = float(np.load(THRESHOLD_PATH))
feature_names = np.load(FEATURES_PATH, allow_pickle=True)
X_test = np.load(X_TEST_PATH)
y_test = np.load(Y_TEST_PATH)

assert X_test.ndim == 2 and X_test.shape[1] == 92
assert len(y_test) == len(X_test)
assert len(feature_names) == 92

print("=" * 48)
print("REFRIGERATOR FAULT DETECTION DEMO")
print("=" * 48)
print("Model loaded successfully.")
print(f"Test observations: {len(X_test)}")
print(f"Input features: {X_test.shape[1]}")
print(f"P95 threshold: {threshold:.6f}")


# --------------------------------------------------
# 4. Calculate reconstruction errors
# --------------------------------------------------

with torch.no_grad():
    inputs = torch.tensor(X_test, dtype=torch.float32, device=device)
    reconstructed = model(inputs)

    errors = torch.mean((inputs - reconstructed) ** 2, dim=1).cpu().numpy()

predictions = errors > threshold

# Dataset labels: 0 = normal, 1 = malfunction
normal_indices = np.where(y_test == 0)[0]
malfunction_indices = np.where(y_test == 1)[0]

# Correctly classified examples
correct_normal = [
    i for i in normal_indices if not predictions[i]
]
detected_malfunctions = [
    i for i in malfunction_indices if predictions[i]
]

print("\nDETECTION SUMMARY")
print("-" * 48)
print(f"Normal observations correctly not flagged: {len(correct_normal)}")
print(f"Malfunctions detected: {len(detected_malfunctions)}")
print(f"Malfunctions missed: {len(malfunction_indices) - len(detected_malfunctions)}")

if not correct_normal:
    print("\nNo correctly classified normal sample was found.")
if not detected_malfunctions:
    print("\nNo detected malfunction sample was found.")

# --------------------------------------------------
# 5. Display one example of each, if available
# --------------------------------------------------

def show_result(index, title):
    sample = torch.tensor(
        X_test[index], dtype=torch.float32, device=device
    ).unsqueeze(0)

    with torch.no_grad():
        output = model(sample)

    squared_errors = (
        (sample - output).squeeze(0).cpu().numpy() ** 2
    )

    ranking = np.argsort(squared_errors)[::-1][:5]
    flagged = errors[index] > threshold

    print("\n" + "=" * 48)
    print(title)
    print("=" * 48)
    print(f"Sample index:       {index}")
    print(f"Dataset label:      {'Malfunction' if y_test[index] == 1 else 'Normal'}")
    print(f"Reconstruction MSE: {errors[index]:.6f}")
    print(f"Threshold:          {threshold:.6f}")
    print(f"Prediction:         {'ANOMALY DETECTED' if flagged else 'NO ANOMALY FLAGGED'}")

    print("\nTop 5 reconstruction-error contributors:")
    for rank in ranking:
        print(f"{feature_names[rank]}: {squared_errors[rank]:.6f}")


if correct_normal:
    show_result(correct_normal[0], "NORMAL EXAMPLE")

if detected_malfunctions:
    show_result(detected_malfunctions[0], "DETECTED MALFUNCTION EXAMPLE")

print("\nDemo completed.")
