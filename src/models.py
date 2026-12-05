"""
Anomaly detection and early warning models for PEMFC sensor streams.
Compares:
  1. Statistical Control Limits (3-Sigma baseline)
  2. PCA Reconstruction Error (Linear subspace)
  3. Isolation Forest (Tree-based ensemble)
"""

from typing import Dict, Tuple, Any
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest

from src.preprocessing import FEATURE_COLS, split_train_test_units, engineer_features, load_data

class StatisticalControlLimitBaseline:
    """Rule-based industrial baseline: Multivariate 3-sigma control chart with persistence."""
    def __init__(self, z_threshold: float = 3.0, min_breaches: int = 2):
        self.z_threshold = z_threshold
        self.min_breaches = min_breaches
        self.means = None
        self.stds = None

    def fit(self, X_healthy: pd.DataFrame):
        self.means = X_healthy[FEATURE_COLS].mean()
        self.stds = X_healthy[FEATURE_COLS].std().replace(0, 1e-6)
        return self

    def score(self, df: pd.DataFrame) -> np.ndarray:
        z_scores = np.abs((df[FEATURE_COLS] - self.means) / self.stds)
        # Score is the count of features breaching the 3-sigma threshold
        return (z_scores > self.z_threshold).sum(axis=1).to_numpy()


class PCAReconstructionDetector:
    """Subspace anomaly detector measuring sensor correlation breakdown."""
    def __init__(self, n_components: float = 0.95):
        self.scaler = StandardScaler()
        self.pca = PCA(n_components=n_components, random_state=42)
        self.threshold = None

    def fit(self, X_healthy: pd.DataFrame):
        Z = self.scaler.fit_transform(X_healthy[FEATURE_COLS])
        self.pca.fit(Z)
        return self

    def score(self, df: pd.DataFrame) -> np.ndarray:
        Z = self.scaler.transform(df[FEATURE_COLS])
        Z_reconstructed = self.pca.inverse_transform(self.pca.transform(Z))
        reconstruction_error = np.mean((Z - Z_reconstructed) ** 2, axis=1)
        return reconstruction_error


class IsolationForestDetector:
    """Non-linear ensemble detector for multivariate anomaly scoring."""
    def __init__(self, n_estimators: int = 250):
        self.scaler = StandardScaler()
        self.model = IsolationForest(
            n_estimators=n_estimators,
            contamination="auto",
            random_state=42,
            n_jobs=-1
        )
        self.threshold = None

    def fit(self, X_healthy: pd.DataFrame):
        Z = self.scaler.fit_transform(X_healthy[FEATURE_COLS])
        self.model.fit(Z)
        return self

    def score(self, df: pd.DataFrame) -> np.ndarray:
        Z = self.scaler.transform(df[FEATURE_COLS])
        # Invert score so higher = more anomalous
        return -self.model.score_samples(Z)


def calculate_frozen_threshold(scores_healthy: np.ndarray, target_far: float = 1.0) -> float:
    """
    Computes an anomaly threshold calibrated to allow at most `target_far`%
    false alerts during healthy operations. Frozen before evaluating test units.
    """
    percentile = 100.0 - target_far
    return float(np.percentile(scores_healthy, percentile))


def train_all_models(healthy_ref: pd.DataFrame, target_far: float = 1.0) -> Dict[str, Any]:
    """Trains all three candidate early warning systems on healthy training data."""
    print("🤖 Training Anomaly Detection Models on Healthy Reference Data...")
    
    # 1. Baseline
    baseline = StatisticalControlLimitBaseline(z_threshold=2.8, min_breaches=2).fit(healthy_ref)
    
    # 2. PCA
    pca_detector = PCAReconstructionDetector().fit(healthy_ref)
    pca_scores_train = pca_detector.score(healthy_ref)
    pca_detector.threshold = calculate_frozen_threshold(pca_scores_train, target_far=target_far)
    
    # 3. Isolation Forest
    if_detector = IsolationForestDetector().fit(healthy_ref)
    if_scores_train = if_detector.score(healthy_ref)
    if_detector.threshold = calculate_frozen_threshold(if_scores_train, target_far=target_far)
    
    print(f"  → PCA Calibrated Threshold: {pca_detector.threshold:.4f}")
    print(f"  → Isolation Forest Calibrated Threshold: {if_detector.threshold:.4f}")
    print("✅ All models trained and alarm thresholds calibrated!")
    
    return {
        "baseline": baseline,
        "pca": pca_detector,
        "isolation_forest": if_detector
    }

if __name__ == "__main__":
    from src.preprocessing import load_data, engineer_features, split_train_test_units
    df = load_data()
    featured = engineer_features(df)
    _, _, healthy_ref = split_train_test_units(featured)
    train_all_models(healthy_ref)