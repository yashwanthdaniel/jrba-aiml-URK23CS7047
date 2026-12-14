# Task 2 – Churn Prediction Output

## 1. Project Overview

Developed a machine learning system to predict customer churn using different classification models.

The models evaluated were:
- Baseline model
- Logistic Regression
- Logistic Regression with class balancing
- Decision Tree

## 2. Dataset Information

- Total customers: 600
- Training rows: 450
- Testing rows: 150
- Train-test split: 75:25

## 3. Model Evaluation Results

| Model | Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| Baseline | 0.733 | 0.000 | 0.000 | 0.000 |
| Logistic Regression | 0.800 | 0.750 | 0.375 | 0.500 |
| Balanced Logistic Regression | 0.680 | 0.429 | 0.600 | 0.500 |
| Decision Tree | 0.747 | 0.571 | 0.200 | 0.296 |

## 4. Model Selection

Balanced Logistic Regression was selected because it identifies more customers who are likely to leave.

- Churn recall: 0.600
- Churn precision: 0.429
- F1-score: 0.500

The baseline model achieved 73.3% accuracy but failed to identify churn customers.

## 5. Data Leakage Analysis

A leakage experiment using `final_bill_raised` produced an unusually high F1-score of 0.987.

This feature should not be used because it may contain information unavailable when making a real prediction.

## 6. Cross-Validation

- Cross-validation F1-score: 0.527
- Standard deviation: 0.055

## 7. Fairness Analysis

| Group | Actual Churn % | Predicted Churn % | Recall |
|---|---:|---:|---:|
| Rural | 26.5% | 36.8% | 0.500 |
| Urban | 26.8% | 37.8% | 0.682 |

The model performs differently across Rural and Urban customers. This difference should be investigated before deployment.

## 8. Conclusion

Balanced Logistic Regression provides better churn detection than the baseline model. Further improvements can focus on increasing precision, improving fairness across customer groups, and preventing data leakage.