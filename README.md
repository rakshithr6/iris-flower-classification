# Iris Flower Classification

A machine learning project that classifies Iris flowers into three species —
**Setosa**, **Versicolor**, and **Virginica** — based on sepal and petal measurements.

---

## Table of Contents

- [Overview](#overview)
- [Dataset](#dataset)
- [Project Structure](#project-structure)
- [Models Used](#models-used)
- [Results](#results)
- [Visualizations](#visualizations)
- [Setup & Usage](#setup--usage)

---

## Overview

This project performs end-to-end machine learning classification on the classic Iris dataset:

- Exploratory Data Analysis (EDA) with visualizations
- Training and comparing 4 different machine learning models
- 5-fold cross-validation for robust evaluation
- Confusion matrices and feature importance analysis
- Prediction on new unseen samples

---

## Dataset

| Property | Value |
|---|---|
| File | `Iris.csv` |
| Samples | 150 (50 per class) |
| Features | 4 numeric measurements |
| Classes | 3 species |
| Missing Values | None |

**Features:**
- Sepal Length (cm)
- Sepal Width (cm)
- Petal Length (cm)
- Petal Width (cm)

**Classes:**
- Iris-setosa
- Iris-versicolor
- Iris-virginica

---

## Project Structure

```
codealpha/
│
├── iris_classification.py     # Main script
├── Iris.csv                   # Dataset
├── requirements.txt           # Python dependencies
├── .gitignore
├── README.md
│
├── plot_01_pairplot.png
├── plot_02_boxplots.png
├── plot_03_correlation.png
├── plot_04_confusion_matrices.png
├── plot_05_model_comparison.png
└── plot_06_feature_importance.png
```

---

## Models Used

| Model | Notes |
|---|---|
| Logistic Regression | Linear baseline, max_iter=200 |
| K-Nearest Neighbors | k=5 |
| Random Forest | 100 estimators |
| Support Vector Machine | RBF kernel, C=1.0 |

All models use **StandardScaler** normalization, **stratified 80/20 split**, and **5-fold cross-validation**.

---

## Results

| Model | CV Accuracy | Test Accuracy |
|---|---|---|
| Logistic Regression | 95.00% | 96.67% |
| K-Nearest Neighbors | 95.00% | 96.67% |
| Random Forest | 95.83% | 96.67% |
| **Support Vector Machine** | **96.67%** | **100.00%** |

**Best Model: SVM** — achieved perfect classification on the test set.

```
                 precision    recall  f1-score

    Iris-setosa     1.0000    1.0000    1.0000
Iris-versicolor     1.0000    1.0000    1.0000
 Iris-virginica     1.0000    1.0000    1.0000

       accuracy                         1.0000
```

---

## Visualizations

| File | Description |
|---|---|
| `plot_01_pairplot.png` | Pairwise scatter plots + KDE |
| `plot_02_boxplots.png` | Feature distributions by species |
| `plot_03_correlation.png` | Feature correlation heatmap |
| `plot_04_confusion_matrices.png` | Confusion matrices for all models |
| `plot_05_model_comparison.png` | CV vs Test accuracy comparison |
| `plot_06_feature_importance.png` | Random Forest feature importance |

---

## Setup & Usage

### 1. Clone the repository

```bash
git clone https://github.com/<your-username>/codealpha-iris-classification.git
cd codealpha-iris-classification
```

### 2. Create a virtual environment

```bash
python -m venv venv
venv\Scripts\activate        # Windows
source venv/bin/activate     # macOS / Linux
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run

```bash
python iris_classification.py
```

---

## Requirements

- Python 3.8+
- numpy, pandas, matplotlib, seaborn, scikit-learn

```bash
pip install -r requirements.txt
```
