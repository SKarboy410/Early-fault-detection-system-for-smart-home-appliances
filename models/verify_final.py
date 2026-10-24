from pathlib import Path
import numpy as np
import torch
import torch.nn as nn

# ============================================================
# 1. PATHS AND DEVICE
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "models"

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Device:", device)

# ============================================================
# 2. CHECK REQUIRED ARTIFACTS
# ============================================================

model_path = MODEL_DIR / "autoencoder_final_candidate.pth"
threshold_path = MODEL_DIR / "threshold_p95_candidate.npy"
metadata_path = MODEL_DIR / "final_candidate_metadata.npz"

for path in [model_path, threshold_path, metadata_path]:
    if not path.exists():
        raise FileNotFoundError(f"Missing artifact: {path}")

# ============================================================
# 3. LOAD THRESHOLD AND METADATA
# ============================================================

threshold = float(np.load(threshold_path))

metadata = np.load(metadata_path)

input_dim = int(metadata["input_dim"][0])
percentile = int(metadata["threshold_percentile"][0])

print("\n--- Candidate Metadata ---")
print("Input features:", input_dim)
print("Threshold percentile:", percentile)
print("Training observations:", int(metadata["training_observations"][0]))
print("Calibration observations:", int(metadata["calibration_observations"][0]))
print("Epochs:", int(metadata["epochs"][0]))
print("Learning rate:", float(metadata["learning_rate"][0]))

print("\nSaved threshold:", threshold)

# ============================================================
# 4. DEFINE THE MATCHING MODEL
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


if input_dim != 92:
    raise ValueError(f"Expected 92 input features, found {input_dim}")

model = FaultDetection(input_dim=input_dim).to(device)

model.load_state_dict(
    torch.load(
        model_path,
        map_location=device,
        weights_only=True,
    )
)

model.eval()

# ============================================================
# 5. RUN A BASIC MODEL CHECK
# ============================================================

dummy_input = torch.zeros(
    (1, input_dim),
    dtype=torch.float32,
    device=device,
)

with torch.no_grad():
    reconstructed = model(dummy_input)

if reconstructed.shape != dummy_input.shape:
    raise RuntimeError("Output shape does not match input shape.")

if not torch.isfinite(reconstructed).all():
    raise RuntimeError("Model output contains NaN or infinite values.")

print("\n--- Verification Results ---")
print("Model file exists: Yes")
print("Threshold file exists: Yes")
print("Metadata file exists: Yes")
print("Model weights loaded: Yes")
print("Input shape:", tuple(dummy_input.shape))
print("Output shape:", tuple(reconstructed.shape))
print("Output contains only finite values: Yes")
print("\nCandidate artifacts verified successfully.")