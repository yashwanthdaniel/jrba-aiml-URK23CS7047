
# Bug Fix Report

| # | Function | What goes wrong | Cause in code | Fix | How I found it |
|---|---|---|---|---|---|
| 1 | encode_labels | Uppercase and extra spaces cause errors | Labels used directly as dictionary keys | Used strip() and lower() | Label encoding tests |
| 2 | split_and_scale | Data leakage occurs | Scaler fitted before train-test split | Split first and fit scaler only on training data | Scaler mean test |
| 3 | apply_threshold | Probability equal to threshold is classified incorrectly | Used > instead of >= | Changed to >= | Threshold test |
| 4 | confusion_counts | False positives and false negatives are counted incorrectly | FP and FN conditions were reversed | Corrected the conditions | Confusion matrix tests |
| 5 | precision_recall | Division by zero causes an error | No zero-denominator check | Added denominator checks | Zero precision/recall test |
| 6 | f1 | F1 score is calculated incorrectly | Used arithmetic mean instead of harmonic mean | Used 2 * P * R / (P + R) | F1 score test |
