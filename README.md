# dobariya_yesha_finalproject
**Name:** Yesha Dobariya  
**Email:** yd326@njit.edu  
**Course:** CS634 - Data Mining  
**Instructor:** Dr. Yasser Abduallah  
**Title:** Binary Classification of Heart Disease using KNN, RF and LSTM.

## Project Overview

This project aims to predict heart disease using three primary models:
#### 1. K-Nearest Neighbors (KNN)
#### 2. Random Forest (RF)
#### 3. Long Short-Term Memory (LSTM)

The performance of these models is evaluated using 10-fold cross-validation and a wide range of metrics such as Accuracy, Precision, Recall, F1-Score, AUC, TSS, HSS, Brier Score, and more. A supplementary Support Vector Machine (SVM) model was also included for extended comparison but not used as a main model.

## Key Features

- Complete preprocessing pipeline (scaling, reshaping for LSTM)
- Implementation of KNN, RF, and LSTM models
- 10-fold cross-validation for all algorithms
- Automatic calculation of all metrics (TP, TN, FP, FN, AUC, TSS, HSS, BS, etc.)
- ROC curves and fold-wise metric tables
- Confusion matrices and performance visualizations
- Organized, modular, and reproducible codebase

## Visualizations Included

- ROC Curves (KNN, RF, LSTM)
- Confusion Matrices
- LSTM Training Loss/Accuracy Curves
- Fold-wise Metric Tables
- Feature Distribution & Histograms

## Implementation
- Programming Language: This project is implemented in Python 3.10, widely used for machine learning and deep learning.
- Development Environment: Jupyter Notebook / Google Colab or Python Scripts

## How to run the Project
- Option 1: Run Using Python Script: **python dobariya_yesha_finalproject.py**
- Option 2: Run Using Jupyter Notebook: **dobariya_yesha_finalproject.ipynb**
  
## Technologies Used
- Python 3.10
- NumPy 1.26.4
- Pandas 2.2.2
- scikit-learn 1.5.1
- TensorFlow 2.16.1
- Matplotlib 3.9.1
- Seaborn 0.13.2
- Jupyter Notebook 1.0.0

## Installation Commands
- Install everything using requirements.txt: pip install -r requirements.txt
- install individually: pip install numpy pandas scikit-learn tensorflow keras matplotlib seaborn

## Results Summary

- LSTM achieved the best performance with AUC = 0.82, capturing complex, non-linear relationships effectively.
- Random Forest and KNN achieved AUC ≈ 0.79, with RF being more stable across folds.
- Deep learning demonstrated strong potential for medical prediction tasks compared to classical ML models.

