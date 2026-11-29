# CSE422
# Adult Income Prediction Using Machine Learning

## Project Overview

This project was developed as part of the **CSE422: Artificial Intelligence Lab** course at BRAC University.

The objective of this project is to predict whether an individual's annual income exceeds $50,000 based on demographic, educational, and employment-related attributes using machine learning techniques.

The project implements both supervised and unsupervised learning algorithms, along with exploratory data analysis, data preprocessing, model training, and comparative performance evaluation.

## Project Objectives

- Analyze and understand the Adult Income dataset.
- Identify relationships between input features and income levels.
- Handle missing values, categorical variables, and class imbalance.
- Train multiple machine learning classification models.
- Compare model performance using different evaluation metrics.
- Discover hidden patterns through K-Means clustering.
- Identify the best-performing classification model based on experimental results.

## Dataset Description

The project uses the **Adult Income Dataset**, also known as the Census Income Dataset.

The dataset contains demographic and socioeconomic attributes, including:

| Feature | Description |
|---|---|
| Age | Age of the individual |
| Workclass | Employment category |
| Fnlwgt | Census sampling weight |
| Education | Educational qualification |
| Education-num | Numerical representation of education |
| Marital-status | Marital status |
| Occupation | Type of occupation |
| Relationship | Household relationship |
| Race | Racial category |
| Sex | Recorded sex |
| Capital-gain | Capital gains |
| Capital-loss | Capital losses |
| Hours-per-week | Weekly working hours |
| Native-country | Country of origin |
| Income | Target variable |

### Problem Type

This is a **binary classification problem**, where the target variable consists of two classes:

- **Class 0:** Annual income ≤ $50,000
- **Class 1:** Annual income > $50,000

## Project Workflow

```text
Adult Income Dataset
         |
         v
Exploratory Data Analysis
         |
         v
Data Cleaning and Preprocessing
         |
         v
Stratified Train-Test Split
         |
         v
Supervised Model Training
         |
         v
Model Evaluation and Comparison
         |
         v
Final Results and Conclusion
```

K-Means clustering is performed separately using the preprocessed input features without income labels.

## Exploratory Data Analysis (EDA)

Exploratory data analysis is performed to understand the dataset's characteristics, distributions, and relationships.

The analysis includes:

- Dataset dimensions and feature types
- Missing value identification
- Income class distribution
- Feature correlation heatmap
- Education versus income analysis
- Age versus income analysis
- Numerical feature distributions
- Class imbalance analysis

Visualization is performed using Matplotlib and Seaborn.

## Data Preprocessing

### Missing Value Handling

Missing or unknown values are identified and handled through appropriate imputation techniques to retain useful information and prepare the dataset for model training.

### Categorical Encoding

Categorical features are converted into numerical representations so that machine learning algorithms can process them.

### Feature Scaling

StandardScaler is used to standardize features and reduce the influence of differences in numerical ranges.

### Class Imbalance Handling

Class imbalance is examined to understand its potential effect on classification performance. Any resampling technique should be applied exclusively to the training dataset to prevent data leakage.

### Dataset Splitting

The dataset is divided using stratified sampling:

| Dataset | Percentage |
|---|---:|
| Training set | 80% |
| Testing set | 20% |

Stratified splitting preserves the original class proportions in both subsets.

## Supervised Learning Models

Four supervised machine learning models are implemented and compared.

### 1. Gaussian Naive Bayes

A probabilistic classification algorithm based on Bayes' theorem that assumes conditional independence among features.

### 2. Logistic Regression

A binary classification algorithm that estimates the probability of an individual belonging to a particular income class.

**Configuration:**

- Maximum iterations: 1000
- Random state: 0

### 3. Decision Tree Classifier

A tree-based classification algorithm that makes predictions through hierarchical decision rules.

**Configuration:**

- Criterion: Entropy
- Maximum depth: 10
- Random state: 0

### 4. Artificial Neural Network (ANN)

A Multi-Layer Perceptron (MLP) classifier is implemented to capture complex and nonlinear relationships between input features.

**Network architecture:**

```text
Input Layer
     |
Hidden Layer 1 (64 neurons)
     |
Hidden Layer 2 (32 neurons)
     |
Binary Classification Output
```

**Configuration:**

- Hidden layers: (64, 32)
- Activation function: ReLU
- Optimizer: Adam
- Maximum iterations: 500
- Random state: 42

## Unsupervised Learning

### K-Means Clustering

K-Means clustering is applied to identify natural groupings within the dataset without using the income target variable.

The algorithm groups individuals based on similarities among their input features.

### Principal Component Analysis (PCA)

PCA is used to reduce the high-dimensional feature space into two principal components for cluster visualization.

- PC1: First principal component
- PC2: Second principal component
- Number of clusters: 2

The resulting scatter plot provides a two-dimensional representation of the clusters. Cluster membership does not necessarily correspond to actual income classes.

## Model Evaluation

The supervised learning models are evaluated using the following performance metrics:

| Metric | Purpose |
|---|---|
| Accuracy | Measures overall correct predictions |
| Precision | Measures the reliability of positive predictions |
| Recall | Measures the proportion of actual positives identified |
| F1-Score | Balances precision and recall |
| Error Rate | Measures the proportion of incorrect predictions |
| Confusion Matrix | Displays correct and incorrect classifications |
| ROC Curve | Evaluates classification across different thresholds |
| AUC Score | Measures the ability to distinguish between classes |

### Model Comparison

The project generates the following evaluation outputs:

- Model accuracy comparison bar chart
- Precision, recall, and F1-score comparison
- Individual confusion matrices
- Classification reports
- Combined ROC curves
- AUC score comparison
- Comprehensive performance summary
- K-Means cluster visualization

The best-performing model is identified based on the experimental evaluation results.

## Technologies and Libraries

| Technology | Purpose |
|---|---|
| Python | Programming language |
| Google Colab | Development environment |
| Pandas | Data manipulation and analysis |
| NumPy | Numerical computations |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| Scikit-learn | Machine learning and evaluation |

## Getting Started

### Install Dependencies

```bash
pip install pandas numpy matplotlib seaborn scikit-learn
```

If the notebook uses SMOTE:

```bash
pip install imbalanced-learn
```

### Run the Project

1. Download or clone this repository.
2. Open the project notebook in Google Colab or Jupyter Notebook.
3. Upload the Adult Income dataset.
4. Run the notebook cells sequentially.
5. Review the generated visualizations and evaluation results.

### Load the Dataset in Google Colab

```python
import pandas as pd
import io
from google.colab import files

uploaded = files.upload()
filename = next(iter(uploaded))

df = pd.read_csv(io.BytesIO(uploaded[filename]))
df.head()
```

## Google Colab Notebook

[Open Project Notebook in Google Colab](https://colab.research.google.com/drive/1WY43VRv0uuFph9-dOH-_-i61mDHBn_m0?usp=sharing)

## Challenges

- Handling missing and categorical values
- Addressing class imbalance
- Selecting appropriate preprocessing techniques
- Preventing overfitting and data leakage
- Comparing models using multiple evaluation metrics
- Visualizing high-dimensional data
- Understanding potential demographic biases

## Future Improvements

- Hyperparameter optimization using GridSearchCV
- Stratified cross-validation
- Additional ensemble models such as Random Forest and XGBoost
- Feature importance analysis
- Improved class imbalance handling
- Fairness and bias evaluation
- Explainable AI techniques such as SHAP

## Conclusion

This project demonstrates the application of supervised and unsupervised machine learning techniques to an income classification problem.

Through exploratory data analysis, preprocessing, model training, and comparative evaluation, the project investigates how different algorithms perform on demographic and socioeconomic data.

The results highlight the importance of appropriate preprocessing, reliable evaluation metrics, and model selection in developing machine learning systems.

The project is intended for educational and research purposes rather than real-world employment or financial decision-making.

## Academic Information

- **Course:** CSE422 – Artificial Intelligence
- **Project Type:** Machine Learning Lab Project
- **Institution:** BRAC University
- **Semester:** Fall 2026

## Acknowledgements

- Department of Computer Science and Engineering, BRAC University
- CSE422 course instructors and lab materials
- UCI Machine Learning Repository
- Scikit-learn documentation

## Dataset Reference

[Adult Dataset – UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/2/adult)
