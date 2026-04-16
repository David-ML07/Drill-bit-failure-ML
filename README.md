# Drill-bit-failure-ML
ML-powered system for predicting drill bit failure using real drilling data. Features advanced feature engineering, high recall performance, and real-time deployment via Streamlit.
## Overview

## Tech Stack
Python | Pandas | NumPy | XGBoost | 
Scikit-learn | Streamlit | Matplotlib | Joblib

## Dataset
Volve Field Dataset — Equinor (North Sea)
419,747 rows | 9 drilling parameters | 525 hours
https://www.kaggle.com/datasets/imranulhaquenoor/volve-dataset-well-f-9-a

## Results
WARNING Recall:   99.8%
AUC-ROC:          0.999
False Alarm Rate: 0.0%
Net Savings:      $540,000 (test section)
Annual Projection: $32.4M per well

## Pipeline
Phase 1 — Data Loading
Phase 2 — Preprocessing & Cleaning  
Phase 3 — Feature Engineering (87 features)
Phase 4 — Model Training (XGBoost + IsoForest)
Phase 5 — Backtesting & Business Validation
Phase 6 — Streamlit Dashboard Deployment
Phase 7 — Monitoring & Retraining

## How to Run
pip install -r requirements.txt
streamlit run dashboard.py

## Author
David Ajala — Chemical Engineering Student
Federal University of Technology Akure, Nigeria
