# GraphSAGE for Anomaly Detection in UNSW-NB15

## 📌 Project Overview
This repository contains an implementation of the GraphSAGE model using PyTorch Geometric for anomaly detection in network traffic. The UNSW-NB15 dataset is used to represent network records as graph nodes, enabling structural learning of traffic behavior.

---

## 📊 Dataset
The project uses two official files from the [UNSW-NB15 Kaggle repository](https://www.kaggle.com/datasets/mrwellsdavid/unsw-nb15):

- `UNSW_NB15_training-set.csv`
- `UNSW_NB15_testing-set.csv`

> Please download these files manually and place them in the project directory before running the notebook.

---

## ⚙️ Execution Steps

1. **Data Loading & Cleaning**
   - Merge training and testing sets
   - Remove missing values and irrelevant columns

2. **Preprocessing**
   - Encode categorical columns (`proto`, `state`) using LabelEncoder
   - Select key features:  
     `ct_dst_src_ltm`, `ct_dst_ltm`, `dbytes`, `sbytes`, `state`, `proto`, `sload`, `rate`
   - Apply SMOTE to balance class distribution
   - Standardize features using StandardScaler
   - Split data into 80% training and 20% testing with stratification

3. **Graph Construction**
   - Each record is treated as a node
   - Edges are built using k-Nearest Neighbors (k=5)
   - Training and testing masks are created for graph supervision

4. **Model Design**
   - Two-layer GraphSAGE with `SAGEConv`
   - ReLU activation and Dropout (0.3)
   - Trained using Adam optimizer and CrossEntropyLoss for 50 epochs

5. **Evaluation**
   - Metrics: Accuracy, Precision, Recall, F1 Score, AUC-ROC
   - Visualizations:
     - Figure 3: Loss vs Epoch
     - Figure 4: AUC-ROC Curve
     - Figure 5: Confusion Matrix
     - Figure 6: Precision vs Recall per Class

6. **Benchmark Comparison**
   - LightGBM model trained on same features
   - Achieved high accuracy (~99%) but suffered from overfitting
   - GraphSAGE showed better generalization and balanced performance

---

## 📦 Requirements

```txt
pandas
numpy
scikit-learn
matplotlib
seaborn
torch
torch-geometric
imbalanced-learn
lightgbm
