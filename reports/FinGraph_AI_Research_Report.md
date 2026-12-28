# FinGraph AI - Comprehensive Research Report

### Abstract
Detecting financial crime in transaction networks requires robust structural and temporal generalization. We evaluate classical and GNN models on the Elliptic Bitcoin Dataset under a strict chronological split (Train <= 27, Validation 28-34, Test >= 35). Our findings demonstrate that while GNNs capture relational topologies, tabular ensembles trained with graph-derived degree features achieve highly calibrated, state-of-the-art results.

### Methodology & Structural Features
We augmented the 165 anonymous features with three graph-derived directed degree properties: out-degree, in-degree, and total degree. We fitted our baseline estimators and validated GNN architectures using early stopping to optimize validation F1-scores prior to executing test evaluations.

### Summary Results Comparison
- **Random Forest**: F1-Score: `0.7737` | Precision: `0.8473` | Recall: `0.7119` | FPR: `0.89%`
- **XGBoost**: F1-Score: `0.7261` | Precision: `0.7932` | Recall: `0.6694` | FPR: `1.21%`
- **GraphSAGE**: F1-Score: `0.4912` | Precision: `0.4088` | Recall: `0.6150` | FPR: `6.18%`
- **GCN**: F1-Score: `0.3835` | Precision: `0.3624` | Recall: `0.4072` | FPR: `4.98%`
- **Logistic Regression**: F1-Score: `0.2665` | Precision: `0.1577` | Recall: `0.8615` | FPR: `31.98%`
