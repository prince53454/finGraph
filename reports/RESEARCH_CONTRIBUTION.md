# FinGraph AI - Research Contribution & Scientific Honesty

## 1. Academic Context
In financial crime analytics, traditional transaction monitoring systems rely heavily on rule-based thresholds or local feature-based machine learning (e.g., XGBoost, Random Forest). These methods analyze transactions as isolated events, ignoring the interconnected structural topology of capital flow. Recent advances in Graph Neural Networks (GNNs) allow the learning of relational representations by passing messages along transaction edges.

## 2. Our Core Scientific Contributions
- **Strict Chronological Generalization Pipeline**: Many GNN papers on the Elliptic dataset use transductive random splits which leak future transaction properties into past training. FinGraph AI implements a strict chronological partition (Train <= 27, Validation 28-34, Test >= 35) to measure true temporal out-of-distribution generalization.
- **Tabular versus Topological Ablation**: A controlled study evaluating model performance under fully connected versus disconnected topologies. This isolates and quantifies the absolute gain contributed strictly by neighborhood message aggregation over raw node features.
- **Unified Explainer and Calibration Workspace**: Incorporating Expected Calibration Error (ECE) and Local Counterfactual Pivots into a staging React portal, allowing forensic investigators to interpret GNN attributions on graph-derived features.
