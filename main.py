"""
End-to-End Customer Analytics Pipeline Orchestrator
Master Entrypoint: main.py

Coordinates all execution phases:
- Phase 1: Data Cleaning & Profiling (Dual-Layer Funnel)
- Phase 2: SQL Dimensional Warehouse (DuckDB Star Schema)
- Phase 3: RFM Segmentation & KMeans Clustering
- Phase 4: Customer Churn Prediction (CatBoost vs Baseline)
- Phase 5: Statistical A/B Testing & Retention Campaign Simulation
- Phase 6: Power BI Data Model & DAX Measure Exports
"""

import argparse
import sys
import time
from datetime import datetime
from src.data_processing import clean_and_process_data
from src.sql_pipeline import build_duckdb_warehouse, run_analytical_queries
from src.clustering import load_rfm_data, validate_and_fit_clustering
from src.churn_modeling import prepare_churn_dataset, train_and_evaluate_churn_model
from src.ab_testing import simulate_and_analyze_ab_test
from src.export_powerbi import export_powerbi_tables


def run_pipeline(phases: list[int]) -> None:
    start_time = time.time()
    print("=" * 75)
    print("  CUSTOMER SEGMENTATION, CHURN PREDICTION & RETENTION PIPELINE")
    print(f"  Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 75 + "\n")
    
    # Phase 1
    if 1 in phases:
        print("\n>>> EXECUTING PHASE 1: DATA CLEANING & SEQUENTIAL PROFILING...")
        t0 = time.time()
        clean_and_process_data()
        print(f">>> PHASE 1 COMPLETE ({time.time() - t0:.2f}s)\n")
        
    # Phase 2
    if 2 in phases:
        print("\n>>> EXECUTING PHASE 2: DUCKDB RELATIONAL WAREHOUSE & ANALYTICAL SQL...")
        t0 = time.time()
        build_duckdb_warehouse()
        run_analytical_queries()
        print(f">>> PHASE 2 COMPLETE ({time.time() - t0:.2f}s)\n")
        
    # Phase 3
    if 3 in phases:
        print("\n>>> EXECUTING PHASE 3: RFM SEGMENTATION & KMEANS CLUSTERING...")
        t0 = time.time()
        rfm_df = load_rfm_data()
        validate_and_fit_clustering(rfm_df)
        print(f">>> PHASE 3 COMPLETE ({time.time() - t0:.2f}s)\n")
        
    # Phase 4
    if 4 in phases:
        print("\n>>> EXECUTING PHASE 4: CHURN PREDICTION WITH CATBOOST...")
        t0 = time.time()
        churn_df = prepare_churn_dataset()
        train_and_evaluate_churn_model(churn_df)
        print(f">>> PHASE 4 COMPLETE ({time.time() - t0:.2f}s)\n")
        
    # Phase 5
    if 5 in phases:
        print("\n>>> EXECUTING PHASE 5: STATISTICAL A/B RETENTION EXPERIMENTATION...")
        t0 = time.time()
        simulate_and_analyze_ab_test()
        print(f">>> PHASE 5 COMPLETE ({time.time() - t0:.2f}s)\n")
        
    # Phase 6
    if 6 in phases:
        print("\n>>> EXECUTING PHASE 6: POWER BI DATA MODEL EXPORTS...")
        t0 = time.time()
        export_powerbi_tables()
        print(f">>> PHASE 6 COMPLETE ({time.time() - t0:.2f}s)\n")
        
    total_elapsed = time.time() - start_time
    print("=" * 75)
    print(f"  END-TO-END PIPELINE FINISHED SUCCESSFULLY IN {total_elapsed:.2f}s")
    print("=" * 75)


def main():
    parser = argparse.ArgumentParser(description="Customer Analytics Master Pipeline")
    parser.add_argument("--all", action="store_true", help="Execute all phases sequentially (1 through 6)")
    parser.add_argument("--phase1", action="store_true", help="Execute Phase 1: Data Cleaning & Profiling")
    parser.add_argument("--phase2", action="store_true", help="Execute Phase 2: DuckDB SQL Warehouse")
    parser.add_argument("--phase3", action="store_true", help="Execute Phase 3: RFM KMeans Clustering")
    parser.add_argument("--phase4", action="store_true", help="Execute Phase 4: Churn Modeling (CatBoost)")
    parser.add_argument("--phase5", action="store_true", help="Execute Phase 5: A/B Retention Experimentation")
    parser.add_argument("--phase6", action="store_true", help="Execute Phase 6: Power BI Exports")
    
    args = parser.parse_args()
    
    selected_phases = []
    if args.all or len(sys.argv) == 1:
        selected_phases = [1, 2, 3, 4, 5, 6]
    else:
        if args.phase1: selected_phases.append(1)
        if args.phase2: selected_phases.append(2)
        if args.phase3: selected_phases.append(3)
        if args.phase4: selected_phases.append(4)
        if args.phase5: selected_phases.append(5)
        if args.phase6: selected_phases.append(6)
        
    run_pipeline(selected_phases)


if __name__ == "__main__":
    main()
