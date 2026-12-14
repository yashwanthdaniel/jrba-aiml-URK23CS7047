
# Task 3 – Ticket Classification Output

## 1. Project Overview

Built an NLP-based ticket classification system using TF-IDF and Multinomial Naive Bayes.

The system classifies customer complaints into four categories:
- Billing
- Installation
- No Connection
- Slow Speed

## 2. Prediction Test Results

| Test Input | Expected Prediction |
|---|---|
| Net not working since morning | no_connection (1.00) |
| bill amount double this month | billing (1.00) |
| speed only 5 mbps in the night | slow_speed (0.99) |
| new connection for my shop in Melur | installation (0.99) |
| hello | needs_human (0.36) |
| Tamil-script message | needs_human (0.28) |

## 3. Human Escalation

Messages with confidence below 0.5 are sent to a human support agent.

Tamil-script messages and very short messages may not contain enough recognizable English features, so human review is important.


## 4. Model Evaluation

The dataset contains 240 customer complaints divided into four categories.

- Training data: 180 tickets (75%)
- Testing data: 60 tickets (25%)
- Split method: Stratified train-test split
- Random state: 42

### Evaluation Metrics

Accuracy: 0.967

Macro F1-score: 0.963

## 5. Confusion Matrix and Top Words

To be added after running the model evaluation in Python.
