"""
Evaluation harness for PEM Fuel Cell early warning diagnostics.
Computes:
  - Detection Delay (hours after fault inception)
  - Warning Lead Time (hours of advance notice before functional failure at hour 800)
  - False Alarm Rate (FAR per 100 healthy hours)
"""

from typing import Dict, Any, List
import numpy as np
import pandas as pd

FAILURE_CRITICAL_HOUR = 800  # Stack functional failure threshold

def apply_persistence_filter(breaches: pd.Series, persistence_k: int = 2) -> pd.Series:
    """Requires consecutive hourly breaches to confirm persistent anomaly."""
    alert = breaches.copy()
    for i in range(1, persistence_k):
        alert = alert & breaches.shift(i, fill_value=False)
    return alert

def evaluate_stack_detector(
    df_stack: pd.DataFrame,
    alert_series: pd.Series,
    detector_name: str,
    persistence_k: int = 2,
    failure_hour: int = FAILURE_CRITICAL_HOUR
) -> Dict[str, Any]:
    stack_id = df_stack["stack_id"].iloc[0]
    true_onset = int(df_stack["true_onset_hour"].iloc[0])
    
    # 1. Filter raw breaches with persistence (k=2)
    filtered_alerts = apply_persistence_filter(alert_series, persistence_k)
    alert_indices = df_stack.loc[filtered_alerts, "hour"].tolist()
    
    # 2. False Alarms during healthy phase (hours < true_onset)
    healthy_mask = df_stack["hour"] < true_onset
    healthy_hours_count = healthy_mask.sum()
    false_alert_count = filtered_alerts[healthy_mask].sum()
    far_per_100h = (false_alert_count / healthy_hours_count * 100.0) if healthy_hours_count > 0 else 0.0
    
    # 3. Detection & Lead Time evaluation
    post_onset_alerts = [h for h in alert_indices if h >= true_onset]
    
    if len(post_onset_alerts) > 0:
        first_alert_hour = post_onset_alerts[0]
        detection_delay = first_alert_hour - true_onset
        lead_time_to_failure = max(0, failure_hour - first_alert_hour)
        
        if first_alert_hour < failure_hour:
            status = "Early Warning"
        else:
            status = "Late Alert"
    else:
        first_alert_hour = None
        detection_delay = None
        lead_time_to_failure = 0
        status = "Missed"

    return {
        "detector": detector_name,
        "stack_id": stack_id,
        "onset_h": true_onset,
        "first_alert_h": first_alert_hour,
        "detection_delay_h": detection_delay,
        "lead_time_to_fail_h": lead_time_to_failure,
        "far_pct": round(far_per_100h, 2),
        "status": status
    }

def run_evaluation_benchmark(
    test_df: pd.DataFrame,
    models_dict: Dict[str, Any],
    persistence_k: int = 2
) -> pd.DataFrame:
    results: List[Dict[str, Any]] = []
    
    baseline = models_dict["baseline"]
    pca = models_dict["pca"]
    iforest = models_dict["isolation_forest"]
    
    for stack_id, group in test_df.groupby("stack_id"):
        group = group.sort_values("hour").reset_index(drop=True)
        
        # 1. Baseline
        base_breaches = pd.Series(baseline.score(group) >= baseline.min_breaches)
        results.append(evaluate_stack_detector(group, base_breaches, "Statistical Baseline (3-Sigma)", persistence_k))
        
        # 2. PCA Reconstruction
        pca_scores = pca.score(group)
        pca_breaches = pd.Series(pca_scores > pca.threshold)
        results.append(evaluate_stack_detector(group, pca_breaches, "PCA Reconstruction Error", persistence_k))
        
        # 3. Isolation Forest
        if_scores = iforest.score(group)
        if_breaches = pd.Series(if_scores > iforest.threshold)
        results.append(evaluate_stack_detector(group, if_breaches, "Isolation Forest (ML)", persistence_k))
        
    return pd.DataFrame(results)

if __name__ == "__main__":
    from src.preprocessing import load_data, engineer_features, split_train_test_units
    from src.models import train_all_models
    
    # Configure pandas to display all columns nicely
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 1000)
    
    df = load_data()
    featured = engineer_features(df)
    _, test_df, healthy_ref = split_train_test_units(featured)
    
    models = train_all_models(healthy_ref)
    results_df = run_evaluation_benchmark(test_df, models)
    
    print("\n Benchmark Results on Unseen Test Stacks (FC4 & FC5):")
    print(results_df.to_string(index=False))