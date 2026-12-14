# Model Card – Customer Churn Prediction

## 1. What the Model Does

This project predicts whether a telecom customer is likely to leave the service. It helps MFN identify customers who may need retention calls and offers. Four machine learning models were compared to identify a suitable churn prediction model.

## 2. Data

The model uses cleaned customer data containing 600 records. The dataset was divided into 450 training records and 150 testing records using stratified splitting. Numerical features include tenure, monthly fee, average speed, outages, support calls and late payments. Categorical features include plan and payment mode.

Customer ID, area, area type and final_bill_raised were excluded from the normal model. Area type was used only for fairness evaluation.

## 3. Results

| Model | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Baseline | 0.733 | 0.000 | 0.000 | 0.000 |
| Logistic | 0.800 | 0.750 | 0.375 | 0.500 |
| Logistic Balanced | 0.680 | 0.429 | 0.600 | 0.500 |
| Decision Tree | 0.747 | 0.571 | 0.200 | 0.296 |
| Leakage | 0.993 | 1.000 | 0.975 | 0.987 |

The balanced logistic model achieved an F1 score of 0.500 and recall of 0.600. Its five-fold cross-validation F1 was 0.527 ± 0.055.

## 4. Fairness Check

The fairness report showed that Rural customers had a recall of 0.500, while Urban customers had a recall of 0.682. Actual churn rates were similar: 26.5% for Rural and 26.8% for Urban customers. MFN should investigate why the model identifies fewer Rural churners and regularly monitor performance across groups.

## 5. Limitations and Safe Use

The model is based on historical customer data and cannot guarantee that a customer will leave. It should support human decision-making, not make automatic decisions about customers. Predictions should not be used to deny services or discriminate against customers based on location. The leakage experiment achieved unusually high results because final_bill_raised contains information that would not be available when predicting future churn. It must not be used in the real model.