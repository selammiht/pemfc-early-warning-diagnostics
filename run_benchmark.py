"""
End-to-end benchmark script comparing early-warning diagnostics.
Aggregates lead times and false alert rates across unseen fuel cell units.
"""

import pandas as pd
from src.preprocessing import load_data, engineer_features, split_train_test_units
from src.models import train_all_models
from src.evaluate import run_evaluation_benchmark

def main():
    print("=" * 80)
    print("PEMFC EARLY FAULT WARNING BENCHMARK")
    print("Data Partition: FC1-FC3 (Train Reference) | FC4-FC5 (Unseen Test Units)")
    print("=" * 80)
    
    df = load_data()
    featured = engineer_features(df)
    train_df, test_df, healthy_ref = split_train_test_units(featured)
    
    models = train_all_models(healthy_ref, target_far=1.0)
    results = run_evaluation_benchmark(test_df, models, persistence_k=2)
    
    print("\n" + "-" * 80)
    print("DETAILED TEST UNIT EVALUATION (FC4, FC5)")
    print("-" * 80)
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 1000)
    print(results.to_string(index=False))
    
    summary = results.groupby("detector").agg(
        avg_lead_time_hours=("lead_time_to_fail_h", "mean"),
        avg_detection_delay_hours=("detection_delay_h", "mean"),
        avg_false_alarm_rate_pct=("far_pct", "mean")
    ).reset_index()
    
    print("\n" + "=" * 80)
    print("SUMMARY COMPARATIVE PERFORMANCE MATRIX")
    print("=" * 80)
    print(summary.to_string(index=False))
    print("=" * 80)

if __name__ == "__main__":
    main()
    