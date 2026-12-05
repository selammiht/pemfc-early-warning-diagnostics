"""
Evaluation harness for PEM Fuel Cell early warning diagnostics.
Calculates warning lead time, false alarm rate (FAR), and missed detections.
"""

from typing import Dict, Any, List
import numpy as np
import pandas as pd

def apply_persistence_filter(breaches: pd.Series, persistence_k: int = 2) -> pd.Series:
    """
    Requires `persistence_k` consecutive hourly breaches to confirm a persistent alert.
    Prevents transient sensor spikes from creating false alarms.
    """
    alert = breaches.copy()
    for i in range(1, persistence_k):
        alert = alert & breaches.shift(i, fill_value=False)
    return alert

def evaluate_stack_detector(
    df_stack: pd.DataFrame,
    alert_series: pd.Series,
    detector_name: str,
    persistence_k: int = 2
) -> Dict[str, Any]:
    """
    Evaluates early warning performance on a single stack trajectory:
    - Warning Lead Time (hours prior to true degradation onset)
    - False Alarm Rate per 100 healthy operating hours
    - Detection Status (Early Warning / Late / Missed)
    """
    stack_id = df_stack["stack_id"].iloc[0]
    true_onset = int(df_stack["true_onset_hour"].iloc[0])
    
    # Filter with persistence
    filtered_alerts = apply_persistence_filter(alert_series, persistence_k)
    alert_hours = df_stack.loc[filtered_alerts, "hour"].tolist()
    
    # Calculate False Alerts during healthy stage (before true onset)
    healthy_mask = df_stack["hour"] < true_onset
    healthy_hours_count = healthy_mask.sum()
    false_alert_count = filtered_alerts[healthy_mask].sum()
    
    far_per_100h = (false_alert_count / healthy_hours_count * 100.0) if healthy_hours_count > 0 else 0.0
    
    # Calculate Lead Time
    if len(alert_hours) > 0:
        first_alert_hour = alert_hours[0]
        lead_time = true_onset - first_alert_hour
        
        if first_alert_hour <= true_onset:
            status = "Early Warning"
        else:
            status = "Late Alert"
    else:
        first_alert_hour = None
        lead_time = 0
        status = "Missed"

    return {
        "detector": detector_name,
        "stack_id": stack_id,
        "true_onset_hour": true_onset,
        "first_alert_hour": first_alert_hour,
        "lead_time_hours": lead_time,
        "false_alarm_rate_pct": round(far_per_100h, 2),
        "status": status
    }

def run_evaluation_benchmark(
    test_df: pd.DataFrame,
    models_dict: Dict[str, Any],
    persistence_k: int = 2
) -> pd.DataFrame:
    """
    Runs full comparative benchmark across all unseen test fuel cell stacks.
    """
    results: List[Dict[str, Any]] = []
    
    baseline = models_dict["baseline"]
    pca = models_dict["pca"]
    iforest = models_dict["isolation_forest"]
    
    for stack_id, group in test_df.groupby("stack_id"):
        group = group.sort_values("hour").reset_index(drop=True)
        
        # 1. Baseline Alerts
        base_breaches = pd.Series(baseline.score(group) >= baseline.min_breaches)
        res_base = evaluate_stack_detector(group, base_breaches, "Statistical Baseline (3-Sigma)", persistence_k)
        results.append(res_base)
        
        # 2. PCA Reconstruction Alerts
        pca_scores = pca.score(group)
        pca_breaches = pd.Series(pca_scores > pca.threshold)
        res_pca = evaluate_stack_detector(group, pca_breaches, "PCA Reconstruction Error", persistence_k)
        results.append(res_pca)
        
        # 3. Isolation Forest Alerts
        if_scores = iforest.score(group)
        if_breaches = pd.Series(if_scores > iforest.threshold)
        res_if = evaluate_stack_detector(group, if_breaches, "Isolation Forest (ML)", persistence_k)
        results.append(res_if)
        
    return pd.DataFrame(results)

if __name__ == "__main__":
    from src.preprocessing import load_data, engineer_features, split_train_test_units
    from src.models import train_all_models
    
    df = load_data()
    featured = engineer_features(df)
    train_df, test_df, healthy_ref = split_train_test_units(featured)
    
    models = train_all_models(healthy_ref)
    results_df = run_evaluation_benchmark(test_df, models)
    print("\n Benchmark Results on Unseen Stacks:")
    print(results_df[["detector", "stack_id", "first_alert_hour", "lead_time_hours", "false_alarm_rate_pct", "status"]])
