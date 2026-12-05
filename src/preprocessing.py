"""
Data preprocessing and feature engineering module for PEMFC sensor time series.
Extracts electrochemical degradation indicators and prepares leakage-safe unit splits.
"""

from pathlib import Path
import numpy as np
import pandas as pd

PROCESSED_DIR = Path("data/processed")
DATASET_PATH = PROCESSED_DIR / "pemfc_aging_dataset.csv"

CELL_COLS = [f"u_cell_{i}" for i in range(1, 6)]
FEATURE_COLS = [
    "stack_voltage",
    "cell_voltage_spread",
    "volt_slope_24h",
    "temperature",
    "pressure_air",
    "pressure_h2",
    "flow_h2",
    "cell_min_voltage"
]

def load_data(filepath: Path = DATASET_PATH) -> pd.DataFrame:
    if not filepath.exists():
        raise FileNotFoundError(f"Dataset not found at {filepath}. Run `python -m src.ingest` first.")
    return pd.read_csv(filepath)

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Computes domain-informed electrochemical health indicators per stack:
    - Cell voltage spread (divergence across individual cells)
    - 24-hour voltage rate of change (dV/dt)
    - Minimum individual cell voltage
    """
    processed_stacks = []
    
    for stack_id, group in df.groupby("stack_id"):
        group = group.sort_values("hour").copy()
        
        # 1. Cell-to-cell voltage spread (heterogeneity is an early degradation sign)
        group["cell_voltage_spread"] = group[CELL_COLS].std(axis=1)
        group["cell_min_voltage"] = group[CELL_COLS].min(axis=1)
        
        # 2. Voltage slope over trailing 24 hours (V/hour)
        group["volt_slope_24h"] = group["stack_voltage"].diff(24) / 24.0
        group["volt_slope_24h"] = group["volt_slope_24h"].bfill()
        
        # 3. Moving average to smooth high-frequency measurement noise
        group["volt_smoothed_12h"] = group["stack_voltage"].rolling(12, min_periods=1).mean()
        
        processed_stacks.append(group)
        
    return pd.concat(processed_stacks, ignore_index=True)

def split_train_test_units(df: pd.DataFrame, train_stacks=None, test_stacks=None):
    """
    Strict unit-based splitting to prevent data leakage.
    FC1, FC2, FC3 -> Training
    FC4, FC5      -> Unseen Test Evaluation
    """
    if train_stacks is None:
        train_stacks = ["FC1", "FC2", "FC3"]
    if test_stacks is None:
        test_stacks = ["FC4", "FC5"]
        
    train_df = df[df["stack_id"].isin(train_stacks)].copy().reset_index(drop=True)
    test_df = df[df["stack_id"].isin(test_stacks)].copy().reset_index(drop=True)
    
    # Healthy reference set: train units during their early operational hours (< 200h)
    healthy_reference = train_df[train_df["hour"] <= 200].copy().reset_index(drop=True)
    
    return train_df, test_df, healthy_reference

def run_preprocessing():
    print("⚙️ Running Preprocessing and Feature Extraction...")
    raw_df = load_data()
    featured_df = engineer_features(raw_df)
    
    train_df, test_df, healthy_ref = split_train_test_units(featured_df)
    
    # Save processed splits
    featured_df.to_csv(PROCESSED_DIR / "pemfc_features_all.csv", index=False)
    print(f"  → Total records: {len(featured_df)}")
    print(f"  → Training set (FC1-FC3): {len(train_df)} rows")
    print(f"  → Test set (FC4-FC5): {len(test_df)} rows")
    print(f"  → Healthy baseline reference: {len(healthy_ref)} rows")
    print("✅ Preprocessing and feature engineering complete!")

if __name__ == "__main__":
    run_preprocessing()