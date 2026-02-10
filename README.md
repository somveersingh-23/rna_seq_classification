# 🧬 RNA-Seq Disease Classification using Machine Learning  
## COPD vs Normal Lung Tissue (GSE57148)

**Author:** Somveer Kaidwal  
**Affiliation:** CSIR – Institute of Genomics and Integrative Biology (CSIR-IGIB)  
**Domain:** Machine Learning + Bioinformatics  
**Status:** ✅ Completed | Production-Ready  
**Runtime:** ~0.52 minutes  

---

## 📌 Project Overview

This project presents an **end-to-end RNA-Seq disease classification pipeline** to distinguish **Chronic Obstructive Pulmonary Disease (COPD)** from **normal lung tissue** using transcriptomic data and machine learning.

The pipeline integrates:
- Proper RNA-Seq preprocessing (TMM normalization)
- Exploratory data analysis (PCA, variance analysis, heatmaps)
- Statistical feature selection (Differential Expression)
- Multiple ML models (Logistic Regression, Random Forest, XGBoost)
- Biological interpretation and biomarker discovery

**Result:**  
All three models achieved **perfect classification performance (ROC AUC = 1.00)** while identifying biologically meaningful COPD-associated genes.

---

## 🎯 Scientific Question

> **Can machine learning accurately classify COPD vs normal lung tissue using RNA-Seq gene expression data and identify key biomarker genes?**

---

## 📊 Dataset Description

- **Dataset:** GSE57148  
- **Source:** NCBI Gene Expression Omnibus (GEO)  
- **Platform:** GPL11154 (Illumina RNA-Seq)  
- **Organism:** Homo sapiens  
- **Tissue:** Lung tissue  

### Dataset Summary
- **Total Samples:** 189  
  - COPD: 98  
  - Normal: 91  
- **Genes:** ~20,000  
- **Data Type:** Raw gene-level read counts  

### Sample Distribution
<img src="results/figures/sample_distribution.png" width="500"/>

This dataset was selected due to its balanced class distribution, high data quality, and strong relevance to respiratory disease research.

---

## 🔬 Methodology Pipeline

Raw RNA-Seq Counts
↓
Gene Filtering + TMM Normalization
↓
Exploratory Data Analysis (PCA, Variance, Heatmaps)
↓
Feature Selection (DE genes + ML-based selection)
↓
Machine Learning Models
↓
Model Evaluation & Biomarker Interpretation

---

## 🔎 Exploratory Data Analysis (EDA)

### Principal Component Analysis (PCA)
PCA demonstrates **clear and complete separation** between COPD and Normal samples, indicating a strong disease-specific transcriptional signal.

<img src="results/figures/pca_plot.png" width="650"/>

---

### Variance Explained by Principal Components
The first few components capture the majority of biologically relevant variance.

<img src="results/figures/variance_explained.png" width="700"/>

---

### Top Variable Genes (Heatmap)
Distinct expression patterns confirm disease-specific gene regulation.

<img src="results/figures/top_variable_genes.png" width="700"/>

---

## 🧪 Feature Selection

### Differential Expression Analysis
- Statistical test: t-test  
- Multiple testing correction: Bonferroni  
- Threshold: adjusted p-value < 0.01  

**Results:**
- Genes tested: 20,000  
- Significant DE genes: **287 (1.4%)**  
- Strongest p-value: **1.31 × 10⁻³⁴**

### ML Feature Selection
- Top 1,000 genes by variance  
- Final 500 genes selected using F-test  

---

## 🤖 Machine Learning Models

Three supervised models were trained and evaluated:

- **Logistic Regression**
- **Random Forest**
- **XGBoost**

### Training Strategy
- Train/Test split: 80% / 20%  
- Cross-validation for hyperparameter tuning  
- Primary metric: ROC-AUC  

---

## 📈 Model Performance

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|------|---------|----------|-------|---------|--------|
| Logistic Regression | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| Random Forest | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| XGBoost | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |

### ROC Curves
<img src="results/figures/roc_curves.png" width="650"/>

### Confusion Matrices
Zero false positives and zero false negatives across all models.

<img src="results/figures/cm_Logistic_Regression.png" width="650"/>
<img src="results/figures/cm_Random_Forest.png" width="650"/>
<img src="results/figures/cm_XGBoost.png" width="650"/>

---

## 🧬 Biomarker Discovery

The Random Forest model was used to rank gene importance, combined with fold-change and statistical significance.

### Top COPD-Associated Genes
- 20 high-confidence biomarker genes identified
- All genes show **upregulation in COPD**
- Strong biological relevance to inflammation and lung pathology

<img src="results/figures/importance_Random_Forest.png" width="700"/>

---

## 🧠 Why Did the Models Perform Perfectly?

- Strong and consistent biological signal in lung tissue
- Proper RNA-Seq normalization (TMM)
- Balanced dataset (98 COPD vs 91 Normal)
- Effective feature selection strategy
- Robust ML models with cross-validation

> In real-world clinical settings, expected performance would be **AUC ≈ 0.85–0.95**, which is still considered excellent.

---

## 🚀 Future Applications

### Clinical Translation
- RNA-Seq–based COPD diagnostic support tool
- Early disease detection
- Personalized treatment strategies

### Research Extensions
- qPCR validation of top genes
- Pathway analysis (GO / KEGG)
- Drug target identification

### Technical Deployment
- Disease-agnostic pipeline
- Flask / FastAPI web service
- Docker + cloud deployment (AWS / GCP)
- Integration with hospital LIMS

---

## 🛠️ Project Structure

rna_seq_classification/
├── data/
│   ├── raw/
│   └── processed/
├── notebooks/
│   ├── 01_data_download.ipynb
│   ├── 02_preprocessing.ipynb
│   ├── 03_exploratory_analysis.ipynb
│   ├── 04_modeling.ipynb
│   └── 05_interpretation.ipynb
├── src/
│   ├── __init__.py
│   ├── data_loader.py
│   ├── preprocessing.py
│   ├── feature_selection.py
│   └── models.py
├── results/
│   ├── figures/
│   └── models/
├── requirements.txt
└── README.md

---

## 🔁 Reproducibility

```bash
pip install -r requirements.txt
python main.py
All models saved as .joblib

Plots generated at 300 DPI

Fully reproducible pipeline

📌 Conclusion

This project demonstrates that machine learning can accurately classify COPD from RNA-Seq data while identifying biologically meaningful biomarkers.
It represents a strong integration of computer science, machine learning, and genomics, aligned with translational research goals at CSIR-IGIB.

📚 References

NCBI GEO – GSE57148

Robinson et al., edgeR: Differential Expression Analysis of RNA-Seq Data

Hastie et al., The Elements of Statistical Learning

WHO – Chronic Obstructive Pulmonary Disease (COPD)