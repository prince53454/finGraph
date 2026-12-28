# FinGraph AI - Technical Interview Defense Guide

## Class Imbalance & Evaluation Metrics
**Q: Why use Precision-Recall AUC (PR-AUC) instead of standard ROC-AUC for this dataset?**
*A:* The Elliptic dataset is heavily imbalanced (~2% illicit, 98% licit or unknown). ROC-AUC utilizes False Positive Rate ($FPR = FP / (FP + TN)$) which is dominated by the huge number of True Negatives, making the ROC curve look overly optimistic. PR-AUC focuses exclusively on the minority class (Precision vs. Recall), providing an honest representation of detection performance.

## Graph Convolution vs. Temporal Generalization
**Q: What is the difference between transductive and inductive GNN learning on temporal transactions?**
*A:* Transductive learning assumes the entire graph structure (including test node features/edges) is visible during training, and only labels are masked. Inductive learning requires the model to generalize to entirely unseen future subgraphs. FinGraph AI uses inductive validation masks to simulate a true production setting where models cannot peek at future connections.

## GNN Explainer Mechanics
**Q: How does feature attribution explain GNN predictions?**
*A:* By identifying which node attributes contributed most to the logits. Our local explainer calculates feature contribution scores, pointing out which dimensions (e.g., in-degree, out-degree, or specific anonymous features) pushed the model toward predicting an 'Illicit' transaction classification.
