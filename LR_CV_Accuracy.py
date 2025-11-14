import os
import time
from typing import Tuple, Optional, List

import numpy as np
import polars as pl
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler

import matplotlib.pyplot as plt
import seaborn as sns
import scienceplots  
plt.style.use('science')



# ----------------------------
# Data loading utilities
# ----------------------------
def load_kryptonite_dataset(n: int, dataset_type: str = "regular") -> Tuple[pl.DataFrame, Optional[np.ndarray]]:
    """
    Load kryptonite dataset with specified dimension and type.
    Returns (X_df: polars.DataFrame, y: np.ndarray|None)
    """
    if n not in [10, 12, 14, 16, 18, 20]:
        raise ValueError("Dimension must be one of: 10, 12, 14, 16, 18, 20")
    if dataset_type not in ["regular", "hidden"]:
        raise ValueError("Dataset type must be 'regular' or 'hidden'")

    x_file = f"Datasets/{'hidden-' if dataset_type=='hidden' else ''}kryptonite-{n}-X.npy"
    y_file = None if dataset_type == "hidden" else f"Datasets/kryptonite-{n}-y.npy"

    if not os.path.exists(x_file):
        raise FileNotFoundError(f"Missing feature file: {x_file}")

    X_data = np.load(x_file)  # shape (m, d)
    X_df = pl.DataFrame({f"feature_{i}": X_data[:, i] for i in range(X_data.shape[1])})

    y_data = None
    if y_file:
        if not os.path.exists(y_file):
            raise FileNotFoundError(f"Missing label file: {y_file}")
        y_data = np.load(y_file)

    return X_df, y_data


def get_available_dimensions() -> List[int]:
    """Check which kryptonite-* datasets exist locally."""
    dims = []
    for n in [10, 12, 14, 16, 18, 20]:
        if os.path.exists(f"Datasets/kryptonite-{n}-X.npy"):
            dims.append(n)
    return dims


# ----------------------------
# Model
# ----------------------------
class SingleFeatureLogisticModel:
    """
    Logistic regression on a single composite polynomial feature (product of selected standardized raw features).
    feature_expr format: 'x0 x1 x3 x6'  (space-separated; indices refer to raw column indices)
    """

    def __init__(self, feature_expr: str, penalty: str = "l2", C: float = 1.0, random_state: int = 42):
        self.feature_expr = feature_expr
        self.penalty = penalty
        self.C = C
        self.random_state = random_state
        self.indices = [int(tok[1:]) for tok in feature_expr.split()]  # parse x0 x1 ...
        self.input_scaler = StandardScaler()   # for raw X columns
        self.feature_scaler = StandardScaler() # for the single composite feature
        self.clf = LogisticRegression(
            penalty=penalty,
            C=C,
            solver="saga",
            max_iter=5000,
            random_state=random_state,
        )

    def _composite_feature(self, X: np.ndarray, fit: bool = False) -> np.ndarray:
        """
        Build the single feature as the product of standardized selected columns.
        Returns shape (n_samples, 1).
        """
        if fit:
            Xs = self.input_scaler.fit_transform(X)
        else:
            Xs = self.input_scaler.transform(X)
        f = np.prod(Xs[:, self.indices], axis=1, keepdims=True)
        if fit:
            return self.feature_scaler.fit_transform(f)
        else:
            return self.feature_scaler.transform(f)

    def fit(self, X: np.ndarray, y: np.ndarray):
        f = self._composite_feature(X, fit=True)
        self.clf.fit(f, y)
        return self

    def predict(self, X: np.ndarray):
        f = self._composite_feature(X, fit=False)
        return self.clf.predict(f)

    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        f = self._composite_feature(X, fit=False)
        return self.clf.score(f, y)


# ----------------------------
# Single-model CV evaluation
# ----------------------------
def _clone_like(model):
    """Create a fresh copy of `model` for each fold (tries sklearn clone, falls back to custom init)."""
    try:
        from sklearn.base import clone
        return clone(model)
    except Exception:
        pass
    params = {}
    for k in ("feature_expr", "penalty", "C", "random_state"):
        if hasattr(model, k):
            params[k] = getattr(model, k)
    return model.__class__(**params)


def evaluate_model_cv(
    X: np.ndarray,
    y: np.ndarray,
    model,
    n_folds: int = 5,
    random_state: int = 42,
    verbose: bool = True,
):
    """
    Evaluate a single model via stratified K-fold CV.
    Returns dict with mean, std, per-fold scores, and total duration.
    """
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=random_state)
    scores = []
    start = time.time()

    for fold, (train_idx, test_idx) in enumerate(skf.split(X, y), start=1):
        X_train, y_train = X[train_idx], y[train_idx]
        X_test,  y_test  = X[test_idx],  y[test_idx]

        m = _clone_like(model)
        m.fit(X_train, y_train)
        sc = m.score(X_test, y_test)
        scores.append(float(sc))
        if verbose:
            print(f"Fold {fold}/{n_folds}: {sc:.3f}")

    duration = time.time() - start
    mean_acc = float(np.mean(scores))
    std_acc  = float(np.std(scores))
    if verbose:
        print(f"CV → Accuracy: {mean_acc:.3f} ± {std_acc:.3f} (n_folds={n_folds}, {duration:.2f}s)")

    return {
        "mean": mean_acc,
        "std": std_acc,
        "scores": scores,
        "duration_sec": duration,
        "n_folds": n_folds,
    }

# ----------------------------
# Visualisation
# ----------------------------
def generate_accuracy_figure(save_path=None):

    # Plot style
    sns.set_context("poster", font_scale=1.5)
    plt.figure(figsize=(10,8))

    n = [10,12,14,16,18,20]
    target_acc = [0.94, 0.93, 0.92, 0.91, 0.80, 0.75]

    logistic_acc = [0.961, 0.963, 0.968, 0.967, 0.970, 0.972]
    nn_acc       = [0.8, 0.8, 0.8, 0.8, 0.8, 0.8]

    # Target accuracy line (red)
    plt.plot(n, target_acc, c='r', label="Target Accuracies")
    plt.scatter(n, target_acc, c='r')

    ax = plt.gca()

    # Logistic Regression line (blue)
    plt.plot(n, logistic_acc, c='blue', label="Logistic Regression Accuracies")
    plt.scatter(n, logistic_acc, c='blue')

    # Neural Network line (dark green)
    plt.plot(n, nn_acc, c='darkgreen', label="Neural Network Accuracies")
    plt.scatter(n, nn_acc, c='darkgreen')

    # Layout
    plt.ylim((0.6, 1.03))
    plt.xlim((7, 23))
    plt.ylabel("Task Accuracy")
    plt.xlabel("Feature Dimension of Kryptonite-2.0")

    # Legend
    plt.legend()

    plt.tight_layout()
    plt.savefig("accuracy_plot.png", dpi=300, bbox_inches='tight')


# ----------------------------
# Script entry point
# ----------------------------
if __name__ == "__main__":
    available_dims = get_available_dimensions()
    if not available_dims:
        raise SystemExit(
            "No datasets found. Expected files like 'Datasets/kryptonite-10-X.npy' and '-y.npy'."
        )

    # ---- d = 10
    if 10 in available_dims:
        X_df_10, y_10 = load_kryptonite_dataset(10, "regular")
        if y_10 is None:
            raise SystemExit("Labels missing for d=10 regular dataset.")
        X_10 = X_df_10.to_numpy()

        single_feature_model_10 = SingleFeatureLogisticModel(
            feature_expr="x0 x1 x3 x6 x7 x8",
            penalty="l1",
            C=0.05,
            random_state=42,
        )

        print("\n=== d=10 single-model CV ===")
        res_10 = evaluate_model_cv(X_10, y_10, single_feature_model_10, n_folds=5, random_state=42, verbose=True)
        # Optional hold-out example
        # Xtr, Xte, ytr, yte = train_test_split(X_10, y_10, test_size=0.2, random_state=42, stratify=y_10)
        # single_feature_model_10.fit(Xtr, ytr)
        # print("Hold-out accuracy:", single_feature_model_10.score(Xte, yte))

    # ---- d = 12
    if 12 in available_dims:
        X_df_12, y_12 = load_kryptonite_dataset(12, "regular")
        if y_12 is None:
            raise SystemExit("Labels missing for d=12 regular dataset.")
        X_12 = X_df_12.to_numpy()

        single_feature_model_12 = SingleFeatureLogisticModel(
            feature_expr="x0 x1 x2 x4 x6 x8 x9 x10",
            penalty="l1",
            C=0.05,
            random_state=42,
        )

        print("\n=== d=12 single-model CV ===")
        res_12 = evaluate_model_cv(X_12, y_12, single_feature_model_12, n_folds=5, random_state=42, verbose=True)



    # ---- d = 14
    if 14 in available_dims:
        X_df_14, y_14 = load_kryptonite_dataset(14, "regular")
        if y_14 is None:
            raise SystemExit("Labels missing for d=14 regular dataset.")
        X_14 = X_df_14.to_numpy()

        single_feature_model_14 = SingleFeatureLogisticModel(
            feature_expr="x0 x2 x4 x5 x8 x9 x11 x12",
            penalty="l1",
            C=0.05,
            random_state=42,
        )

        print("\n=== d=14 single-model CV ===")
        res_14 = evaluate_model_cv(X_14, y_14, single_feature_model_14, n_folds=5, random_state=42, verbose=True)


    # ---- d = 16
    if 16 in available_dims:
        X_df_16, y_16 = load_kryptonite_dataset(16, "regular")
        if y_16 is None:
            raise SystemExit("Labels missing for d=16 regular dataset.")
        X_16 = X_df_16.to_numpy()

        single_feature_model_16 = SingleFeatureLogisticModel(
            feature_expr="x0 x1 x3 x4 x5 x6 x8 x9 x11 x14",
            penalty="l1",
            C=0.05,
            random_state=42,
        )

        print("\n=== d=16 single-model CV ===")
        res_16 = evaluate_model_cv(X_16, y_16, single_feature_model_16, n_folds=5, random_state=42, verbose=True)




    # ---- d = 18
    if 18 in available_dims:
        X_df_18, y_18 = load_kryptonite_dataset(18, "regular")
        if y_18 is None:
            raise SystemExit("Labels missing for d=18 regular dataset.")
        X_18 = X_df_18.to_numpy()

        single_feature_model_18 = SingleFeatureLogisticModel(
            feature_expr="x0 x2 x3 x4 x7 x8 x10 x11 x13 x16 x17",
            penalty="l1",
            C=0.05,
            random_state=42,
        )

        print("\n=== d=18 single-model CV ===")
        res_18 = evaluate_model_cv(X_18, y_18, single_feature_model_18, n_folds=5, random_state=42, verbose=True)




    # ---- d = 20
    if 20 in available_dims:
        X_df_20, y_20 = load_kryptonite_dataset(20, "regular")
        if y_20 is None:
            raise SystemExit("Labels missing for d=20 regular dataset.")
        X_20 = X_df_20.to_numpy()

        single_feature_model_20 = SingleFeatureLogisticModel(
            feature_expr="x0 x3 x4 x6 x7 x9 x11 x13 x14 x15 x16",
            penalty="l1",
            C=0.05,
            random_state=42,
        )

        print("\n=== d=20 single-model CV ===")
        res_20 = evaluate_model_cv(X_20, y_20, single_feature_model_20, n_folds=5, random_state=42, verbose=True)



    generate_accuracy_figure("accuracy_plot.png")