
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import confusion_matrix


# ============================================================
# 1. PATHS AND DEVICE
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Device:", device)


# ============================================================
# 2. LOAD TRAINING DATA
# ============================================================

X_train = np.load(DATA_DIR / "X_train_scaled.npy")
y_train = np.load(DATA_DIR / "y_train.npy")

feature_names = np.load(
    DATA_DIR / "feature_names.npy",
    allow_pickle=True,
)

assert len(X_train) == len(y_train)
assert X_train.shape[1] == len(feature_names)

print("\nTotal training observations:", len(y_train))
print("Normal:", np.sum(y_train == 0))
print("Malfunction:", np.sum(y_train == 1))


# ============================================================
# 3. CREATE 92-FEATURE AND 88-FEATURE DATASETS
# ============================================================

duplicate_names = [
    "ActP__absolute_maximum",
    "Current__absolute_maximum",
    "Vibration__absolute_maximum",
    "ActP__absolute_maximum.1",
]

duplicate_indices = [
    int(np.where(feature_names == name)[0][0])
    for name in duplicate_names
]

keep_indices = [
    i for i in range(len(feature_names))
    if i not in duplicate_indices
]

X_train_92 = X_train
X_train_88 = X_train[:, keep_indices]

print("\n92-feature data:", X_train_92.shape)
print("88-feature data:", X_train_88.shape)


# ============================================================
# 4. FIVE-FOLD STRATIFIED CROSS-VALIDATION
# ============================================================

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42,
)


def prepare_fold(X, y, train_idx, val_idx):
    # Only normal observations are used for training.
    fold_train_mask = y[train_idx] == 0

    X_fold_train = X[train_idx][fold_train_mask]

    # Validation contains both classes.
    X_fold_val = X[val_idx]
    y_fold_val = y[val_idx]

    return X_fold_train, X_fold_val, y_fold_val


def split_normal_for_calibration(
    X,
    y,
    train_idx,
    fold,
    calibration_size=0.20,
):
    # Keep only normal observations from the outer training fold.
    normal_idx = train_idx[y[train_idx] == 0]

    # Reserve some normal observations for threshold calibration.
    model_idx, calibration_idx = train_test_split(
        normal_idx,
        test_size=calibration_size,
        random_state=100 + fold,
    )

    X_model_train = X[model_idx]
    X_calibration = X[calibration_idx]

    return X_model_train, X_calibration



# ============================================================
# 5. AUTOENCODER ARCHITECTURE
# ============================================================

class FaultDetection(nn.Module):
    def __init__(self, input_dim):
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
# 6. TRAIN ONE FOLD MODEL
# ============================================================

def train_fold_model(X_fold_train, seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    train_tensor = torch.tensor(
        X_fold_train,
        dtype=torch.float32,
    )

    train_loader = DataLoader(
        TensorDataset(train_tensor, train_tensor),
        batch_size=32,
        shuffle=True,
    )

    model = FaultDetection(
        input_dim=X_fold_train.shape[1]
    ).to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=0.001,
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

        if epoch in (0, 24, 49):
            mean_loss = total_loss / len(train_tensor)

            print(
                f"Epoch {epoch + 1:02d}/50 | "
                f"Training MSE: {mean_loss:.4f}"
            )

    return model


# ============================================================
# 7. CALCULATE PER-OBSERVATION RECONSTRUCTION ERRORS
# ============================================================

def calculate_reconstruction_errors(model, X):
    model.eval()

    tensor = torch.tensor(
        X,
        dtype=torch.float32,
        device=device,
    )

    with torch.no_grad():
        reconstructed = model(tensor)

        errors = (
            (tensor - reconstructed) ** 2
        ).mean(dim=1)

    return errors.cpu().numpy()



# ============================================================
# ============================================================
# 8. FOLD-SPECIFIC THRESHOLD CALIBRATION AND EVALUATION
# ============================================================

percentiles = [90, 95, 97]

feature_experiments = [
    ("92-feature", X_train_92),
    ("88-feature", X_train_88),
]

# Accumulate held-out confusion counts for each experiment.
results = {
    (name, percentile): {
        "TP": 0,
        "FP": 0,
        "TN": 0,
        "FN": 0,
    }
    for name, _ in feature_experiments
    for percentile in percentiles
}

# Store calibration thresholds from each fold for stability analysis.
threshold_history = {
    (name, percentile): []
    for name, _ in feature_experiments
    for percentile in percentiles
}

X_dummy = np.zeros((len(y_train), 1))

for fold, (train_idx, val_idx) in enumerate(
    cv.split(X_dummy, y_train),
    start=1,
):
    print(f"\n{'=' * 12} FOLD {fold}/5 {'=' * 12}")

    y_val = y_train[val_idx]

    for name, X in feature_experiments:
        print(f"\n{name}")

        # Separate normal model-training and calibration data.
        X_model_train, X_calibration = (
            split_normal_for_calibration(
                X,
                y_train,
                train_idx,
                fold,
            )
        )

        print(
            "Normal model-training observations:",
            len(X_model_train),
        )
        print(
            "Normal calibration observations:",
            len(X_calibration),
        )

        # Train only on the model-training subset.
        model = train_fold_model(
            X_model_train,
            seed=42 + fold,
        )

        # Calibrate thresholds using normal observations
        # excluded from model training.
        calibration_errors = calculate_reconstruction_errors(
            model,
            X_calibration,
        )

        fold_thresholds = {
            percentile: float(
                np.percentile(calibration_errors, percentile)
            )
            for percentile in percentiles
        }

        # Save thresholds for the stability analysis.
        for percentile, threshold in fold_thresholds.items():
            threshold_history[(name, percentile)].append(threshold)

        # Score the untouched outer validation fold.
        X_val = X[val_idx]
        val_errors = calculate_reconstruction_errors(
            model,
            X_val,
        )

        # Evaluate each threshold on held-out observations.
        for percentile, threshold in fold_thresholds.items():
            predictions = (val_errors > threshold).astype(int)

            tn, fp, fn, tp = confusion_matrix(
                y_val,
                predictions,
                labels=[0, 1],
            ).ravel()

            counts = results[(name, percentile)]

            counts["TP"] += int(tp)
            counts["FP"] += int(fp)
            counts["TN"] += int(tn)
            counts["FN"] += int(fn)

            print(
                f"P{percentile}: threshold={threshold:.5f} | "
                f"TP={tp} FP={fp} "
                f"FN={fn} TN={tn}"
            )


# ============================================================
# 9. AGGREGATE HELD-OUT RESULTS ACROSS ALL FOLDS
# ============================================================

print("\n" + "=" * 65)
print("AGGREGATED FOLD-SPECIFIC THRESHOLD RESULTS")
print("=" * 65)

print(
    "Model | Percentile | Threshold policy | "
    "Precision | Recall | F1 | Balanced Acc. | "
    "False Alarm Rate | TP | FP | FN | TN"
)

for name, _ in feature_experiments:
    for percentile in percentiles:
        counts = results[(name, percentile)]

        tp = counts["TP"]
        fp = counts["FP"]
        tn = counts["TN"]
        fn = counts["FN"]

        precision = (
            tp / (tp + fp) if (tp + fp) else 0.0
        )
        recall = (
            tp / (tp + fn) if (tp + fn) else 0.0
        )
        specificity = (
            tn / (tn + fp) if (tn + fp) else 0.0
        )
        false_alarm_rate = 1 - specificity

        f1 = (
            2 * precision * recall / (precision + recall)
            if (precision + recall) else 0.0
        )

        balanced_accuracy = (recall + specificity) / 2

        print(
            f"{name} | P{percentile} | "
            f"fold-specific | "
            f"{precision:.3f} | {recall:.3f} | "
            f"{f1:.3f} | {balanced_accuracy:.3f} | "
            f"{false_alarm_rate:.3f} | "
            f"{tp} | {fp} | {fn} | {tn}"
        )


# ============================================================
# 10. THRESHOLD STABILITY ACROSS FIVE FOLDS
# ============================================================

print("\n" + "=" * 70)
print("THRESHOLD STABILITY ACROSS FIVE FOLDS")
print("=" * 70)

print(
    f"{'Model':<12} {'Percentile':<12} "
    f"{'Minimum':>10} {'Median':>10} "
    f"{'Maximum':>10} {'Range':>10}"
)

for name, _ in feature_experiments:
    for percentile in percentiles:
        values = np.array(threshold_history[(name, percentile)])

        minimum = np.min(values)
        median = np.median(values)
        maximum = np.max(values)
        spread = maximum - minimum

        print(
            f"{name:<12} P{percentile:<11} "
            f"{minimum:>10.5f} {median:>10.5f} "
            f"{maximum:>10.5f} {spread:>10.5f}"
        )


print("\nCross-validation threshold experiment complete.")
print("No baseline model or threshold was overwritten.")
print("The held-out test set was not loaded or used.")
