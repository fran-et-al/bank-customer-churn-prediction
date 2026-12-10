# bank-customer-churn-prediction
Comparing traditional machine learning (Decision Tree, GridSearchCV-tuned Random Forest) and deep learning (TensorFlow/Keras ANN) alongside Apriori behavioral analysis for bank customer churn prediction.

# Bank Customer Churn Prediction & Behavioral Analysis

## Overview and Business Problem

For retail banks, acquiring new customers is far more expensive than keeping existing ones (Li et al., 2023). When customers close their accounts unexpectedly ("customer churn"), banks lose deposits and long-term relationships, Reaching out to every customer with retention incentives is costly and inefficient.
Using the Bank Customer Churn (Churn_Modelling.csv) dataset (10,000 customer records across 14 demographic, geographic, and account-activity attributes; 79.6% stayed vs. 20.4% churned), this project explores:
1. Which customer traits commonly appear together when clients leave? (Exploratory Behavioral Analysis)
2. How effectively can predictive models rank at-risk customers so retention teams can focus outreach where it matters most? (Traditional Machine Learning vs. Deep Learning)

Note: Findings reflect historical patterns in this dataset and do not prove the root causes of why individual customers leave.

## Approach / Methods

* Behavioral Pattern Discovery (Apriori Rule Mining): Grouped customer attributes into readable profiles to uncover multi-trait combinations linked to higher attrition (mlxtend), kept separate from model training to prevent data leakage.
* Data Preparation: Split data into stratified training (80%) and testing (20%) sets, encoding text categories and standardizing numeric scales (ColumnTransformer) strictly on the training set.
* Traditional Machine Learning & Tuning: Built an interpretable Decision Tree baseline (max_depth=3) and a class-balanced Random Forest classifier, then optimized tree depth, leaf size, and ensemble size using 5-fold GridSearchCV (scikit-learn).
* Deep Learning: Built and trained an Artificial Neural Network (ANN) using TensorFlow / Keras (Dense layers, Dropout, and EarlyStopping) on the exact same train/test split for a direct comparison.

## Key Findings and Results (Unseen Test Set - 2,000 Customers)

* High-Risk Behavioral Profile: Inactive customers over age 45 holding a single banking product showed a 75.2% observed churn rate—nearly 3.7 times the overall average (3.69x lift).
* Traditional ML vs. Deep Learning Tradeoffs: Tuning the Random Forest boosted its ability to catch actual churners (Recall jumped from 44.2% to 67.1%) and achieved the top overall ranking score (0.8654 ROC AUC). Meanwhile, the Keras ANN delivered the highest Precision (79.3%) with very few false alarms, making it well suited when outreach budgets are tight.
* Practical Retention Impact (4.13x Top-Decile Lift): Using the Tuned Random Forest to prioritize just the top 10% highest-risk customers (200 of 2,000 test customers) captures a group with an 84.0% observed churn rate (168 actual churners identified in the top decile alone).

## Repository Contents and How to Run

* **CISB60_Final Project_Bank Customer Churn Prediction & Behavioral Analysis_FD.ipynb** - Jupyter Notebook file with code, visualizations, outputs, and analysis
* **Churn_Modelling.csv** - Retail banking customer dataset (10,000 records)
* **CISB60_Final Project Description** - 1-page executive summary of the project
To run locally: Install numpy pandas matplotlib seaborn scikit-learn tensorflow mlxtend, place Churn_Modelling.csv in the same directory as the .ipynb file, and run all cells.
